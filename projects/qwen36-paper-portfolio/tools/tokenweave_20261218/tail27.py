"""Q32 final prompt chunk. Native linear only. Device work via MAIN.
No service outputs, KV, or generation are altered. No transfer of tensors.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace as NS

import place27 as base
from place27 import emb, check, tw_capture, HERE

START = 32256
N = 512
HEIGHTS = (574, 640, 1024, 1792, 2048, 3584, 4096, 7168, 7700)
OFFSETS = (20, 62)
TAGS = [f"{m}_{o}" for m in HEIGHTS for o in OFFSETS]
KEYS = ("qkv", "z")
PARENT = "tw27-place.MM8MiZyb"
PIN = "ff1d55c64bac387f3c7fe05a6b88d3dc4589f4db2bb189652d44898203701db3"
RECEIPT = "5ac6b4bfdbd403cf9bdfd14f1d69e4873e08976641eeeab1888d6480f8c0758d"
PINS = {"place27.py":"0175ecc66d860bc4936996e8984b9457053ceb6d57c13b8b88a7e55fa18c0ecb",
        "tw27-place-plan.json":"fb38c4b6b84e6361904383b19b019dbaea3e5552aa02d014f18e318d4533745e",
        "tw27-place-audit.json":"0e205c3cde8b05d27dfdb2021f0dc3465a18058b72c1cf3e7a94a25cd7db9ca8"}


def setup():
    check(all(tw_capture.sha(HERE/k) == v for k,v in PINS.items()), "parent changed")
    cfg = base.load_plan(HERE/"tw27-place-plan.json", PIN)
    case = cfg["cases"][0]
    check(case["key"] == "request-20" and case["length"] == START+N, "sample")
    last = case["rows"][-1]
    check((last["start"],last["end"]) == (START, START+N) and
          [(last["loc"][s]["total"],last["loc"][s]["offset"]) for s in ("A","C")]
          == [(7700,20),(574,62)], "tail placement")
    sources = {f:tw_capture.sha(HERE/f) for f in ("tail27.py","tail27_owner.sh")}
    spec = dict(parent=PIN,receipt=RECEIPT,sources=sources,tags=TAGS,
                position=START,count=N,formal=False)
    return cfg, case, dict(spec,pin=base.identity(spec))


def digest(x):
    return sha256(memoryview(x).cast("B")).hexdigest()


def pairs():
    for m in HEIGHTS:
        yield f"offset_{m}",f"{m}_20",f"{m}_62"
    for o in OFFSETS:
        yield f"height_{o}",f"7700_{o}",f"574_{o}"
    yield "original","7700_20","574_62"


def probe(t,m,case):
    ids=base.inputs(case)[START:]
    norm=m.project(ids,offset=20,total=7700)["norm_in"].contiguous()
    source=digest(base.bits(t,norm,N,5120))
    def one(tag):
        height,offset=map(int,tag.split("_"))
        x=norm.new_zeros((height,5120))
        x[offset:offset+N].copy_(norm)
        y=m.gemm(x,m.weights["qkvz"],None)[offset:offset+N]
        return dict(qkv=base.bits(t,y[:,:2560],N,2560),
                    z=base.bits(t,y[:,2560:],N,1536))
    arrays={tag:one(tag) for tag in TAGS}
    hashes={tag:{k:digest(x) for k,x in v.items()} for tag,v in arrays.items()}
    repeat={tag:{k:digest(x) for k,x in one(tag).items()} for tag in reversed(TAGS)}
    delta={label:{k:base.difference(arrays[a][k],arrays[b][k],START)
                  for k in KEYS} for label,a,b in pairs()}
    return dict(norm=source,hashes=hashes,repeat=repeat,delta=delta)


def run(o,cfg,case):
    rank=int(os.environ["LOCAL_RANK"])
    check(0<=rank<4 and os.environ["WORLD_SIZE"]=="4" and
          os.environ["ASCEND_RT_VISIBLE_DEVICES"]=="0,1,2,3","rank")
    check(o.out==Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve()/"results","owner")
    import torch as t
    import torch_npu
    from vllm_ascend.utils import bootstrap_custom_op_env,enable_custom_op
    bootstrap_custom_op_env()
    t.set_num_threads(1)
    t.npu.set_device(rank)
    check(tw_capture.physical(rank)==rank+2,"device mapping")
    enable_custom_op()
    with t.inference_mode(),(o.out/f"rank-{rank}.jsonl").open("x",buffering=1) as log:
        m=emb.load_rank(rank,"npu:"+str(rank),gemm="linear",pins=cfg["weights"][rank])
        head=dict(pin=o.pin,rank=rank,physical=rank+2,worker=os.getpid(),model=m.manifest,
                  torch=t.__version__,torch_npu=torch_npu.__version__)
        print(json.dumps(dict(head=head,**probe(t,m,case)),sort_keys=True),file=log)


def validate(d,ref):
    h=d["hashes"]
    check(set(h)==set(TAGS) and h==d["repeat"] and
          all(set(v)==set(KEYS) and all(re.fullmatch("[0-9a-f]{64}",i) for i in v.values())
              for v in h.values()),"unstable or incomplete")
    for s,tag in (("A","7700_20"),("C","574_62")):
        check(d["norm"]==ref["hashes"][s+".norm_in"] and
              all(h[tag][k]==ref["hashes"][s+"."+k] for k in KEYS),"parent hashes")
    check(set(d["delta"])=={p[0] for p in pairs()},"pairs")
    for label,a,b in pairs():
        metrics=d["delta"][label]
        check(set(metrics)==set(KEYS),"fields")
        for k,r in metrics.items():
            n,v,f=r["rows"],r["values"],r["first"]
            w=base.WIDTH[k]
            check(type(n) is type(v) is int and 0<=n<=N and n<=v<=n*w and
                  (f is None)==(v==0)==(h[a][k]==h[b][k]),"counts")
            if f is not None:
                check(isinstance(f,list) and len(f)==2 and all(type(i) is int for i in f)
                      and START<=f[0]<=START+N-n and 0<=f[1]<w and v<=n*w-f[1],"first")
            if label=="original":
                check(r==ref["delta"][k],"parent difference")


def audit(o,cfg):
    import q64_audit as qa
    import strict24
    root=o.out.parent
    qa.closed(root)
    manifest=HERE/(root.name+".evidence")
    qa.check_list(root,manifest,full=True)
    check(o.out.name=="results" and {x.name for x in o.out.iterdir()}==
          {f"rank-{i}.jsonl" for i in range(4)} and not any(p.is_symlink() for p in root.rglob("*")),
          "worker inventory")
    parent=HERE.parent.parent/PARENT/"results"
    old=base.audit(NS(plan=HERE/"tw27-place-plan.json",pin=PIN,receipt=RECEIPT,out=parent))
    check(base.identity(old)==base.identity(json.loads((HERE/"tw27-place-audit.json").read_bytes())),"parent audit")
    info=emb._ranges(emb.MODEL)
    records=[]
    for i in range(4):
        d=json.loads((o.out/f"rank-{i}.jsonl").read_bytes())
        base.check_head(d["head"],i,o.pin,cfg["weights"][i])
        check(strict24.weight_hashes(info,i)==cfg["weights"][i],"weights")
        ref,=[x for x in map(json.loads,(parent/f"rank-{i}.jsonl").read_bytes().splitlines()[1:])
              if x["length"]==32768 and x["row"]["start"]==START]
        validate(d,ref)
        records.append(d)
    check(len({x["head"]["worker"] for x in records})==4 and
          len({(x["head"]["torch"],x["head"]["torch_npu"],x["norm"]) for x in records})==1,
          "ranks")
    totals={label:{k:sum(d["delta"][label][k]["values"] for d in records) for k in KEYS}
            for label,_,_ in pairs()}
    matches={anchor:[tag for tag in TAGS if all(d["hashes"][anchor]==d["hashes"][tag]
             for d in records)] for anchor in ("7700_20","574_62")}
    return dict(totals=totals,matching_qkv_and_z=matches,reverse_repeats=4*len(TAGS),
                pin=o.pin,receipt=tw_capture.sha(manifest),formal=False,projection_only=True,
                service_cause_proven=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("--out",type=lambda s:Path(s).resolve(strict=True))
    cli.add_argument("--pin")
    opt=cli.parse_args()
    cfg,case,plan=setup()
    if opt.action=="plan":
        print(json.dumps(plan,sort_keys=True))
    else:
        check(opt.pin==plan["pin"] and opt.out,"binding")
        if opt.action=="run":
            run(opt,cfg,case)
        else:
            print(json.dumps(audit(opt,cfg),sort_keys=True))

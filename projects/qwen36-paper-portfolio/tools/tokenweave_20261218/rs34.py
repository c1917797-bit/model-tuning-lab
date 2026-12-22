"""Four TP4 captures: native AR vs RS then AG on the two regular ALT pieces.
Frozen O and Down inputs are independent. The uneven tail always uses native
AR. No AddNorm, matrix evaluation, model state, timing or serving claims.
CPU plan: rs34.py CAPTURE. CPU audit: rs34.py CAPTURE OWNER/results --pin SHA.
"""
import argparse
from datetime import timedelta
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
LIB = Path(os.environ.get("Q38_TW_LIB", HERE)).resolve()
sys.path.insert(0, str(LIB))
import tw_capture as tc
import tw_inputs as ti
from tw_inputs import check, identity, sha

READERS = {"tw_inputs.py":"0a54142db04da63b2f0893ebd1adb17246c3b4ab8b4aaf7195cdd9bb89cae9b4",
           "audit_tw.py":"6bca42626fd70bd0552550e22fc177de6f3fb8e4a273e73477eef469ce24b708",
           "tw_capture.py":"ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000"}
# Ordered SHA256 of comma-separated decimal row numbers from tri21_flow.LAYOUT.
MAPS = {7184:"352b872487a0a98ca14fbeb8d15fa36a4ababe69a9566eadaa96b48f410ddf1e",
        7200:"d2cf13053047a71601317fc241f6dca47f075f870deafc85d56acf705073beee",
        7722:"0173b51c0ef7e67de800ba07940fcbc2322bde4e5a5b7ef463cfd8665825c283",
        7218:"10c0722a07fdc37e709df885a3946fbc1f54805cc531c4c63bf247495511a75e"}
GEOM = ((17,3,7184),(35,2,7200),(48,19,7722),(55,14,7218))
EDGES = (("o","ar1"),("down","ar2"))
WIDTH = 5120
NPU = "2.10.0.post7"


def parts(n):
    k = (n+576)//1152*384
    m = k//12
    a = [[(n*z+11)//12 + i*m + j for z in range(12) for j in range(m)] for i in range(2)]
    used = set(a[0]+a[1])
    a.append([j for j in range(n) if j not in used])
    rows = sum(a, [])
    check(n in MAPS and sorted(rows)==list(range(n)) and
          sha256(",".join(map(str,rows)).encode()).hexdigest()==MAPS[n], "ALT geometry")
    return a


def plan(root, rank=None):
    check(not root.is_symlink() and root.name=="candidate" and
          root.parent.name=="q38tw-frame03.RBT4Om1Z", "wrong capture")
    check(all(Path(sys.modules[Path(f).stem].__file__).resolve()==LIB/f and sha(LIB/f)==h
              for f,h in READERS.items()), "reader mismatch")
    inputs = ti.plan(root, rank)
    frames = inputs["frames"]
    check(tuple((f["step"],f["layer"],f["rows"]) for f in frames)==GEOM, "capture shape")
    env = frames[0]["env"]
    check(set(env)==set(tc.ENV) and env["HCCL_DETERMINISTIC"]=="true"
          and env["ASCEND_RT_VISIBLE_DEVICES"]=="0,1,2,3" and all(f["env"]==env for f in frames),
          "capture environment")
    files = ("rs34.py","rs34_owner.sh")
    cfg = dict(stage="rs34", capture=inputs, readers=READERS, env=env, ranks=[2,3,4,5],
               sources={f:sha(HERE/f) for f in files}, torch_npu=NPU, edges=dict(EDGES),
               pieces={str(n):[len(v) for v in parts(n)] for n in MAPS},
               order={str(n):h for n,h in MAPS.items()}, control="whole and three-piece HCCL SUM",
               candidate="HCCL RS+AG on pieces 0,1 only", formal=False, performance=False)
    cfg["pin"] = identity(cfg)
    return cfg


def bits(t, x):
    import numpy as np
    check(x.dtype==t.bfloat16 and x.ndim==2 and x.shape[1]==WIDTH, "dtype or geometry")
    value = x.detach().contiguous().view(t.int16).cpu().numpy()
    check(not np.any((value & 0x7f80)==0x7f80), "nonfinite")
    return value


def difference(a,b,zones):
    import numpy as np
    check(a.dtype==b.dtype==np.int16 and a.shape==b.shape and a.ndim==2
          and a.shape[1]==WIDTH and len(a)%zones==0, "unequal shapes")
    mask = a!=b
    by_zone = np.count_nonzero(mask.reshape(zones,-1),axis=1).tolist()
    count = sum(by_zone)
    return dict(words=count, first=int(mask.argmax()) if count else -1, zones=by_zone)


def collect(t, dist, src, index, regular):
    """No data-dependent communication. Independent copies for in-place AR and RS."""
    x = t.index_select(src,0,index)
    ar = x.clone()
    dist.all_reduce(ar)
    if not regular:
        return ar,None,None
    k = len(index)
    check(k%12==0 and x.is_contiguous(), "regular partition")
    piece = x.new_empty((k//4,WIDTH))
    dist.reduce_scatter_tensor(piece,x)
    whole = x.new_empty(x.shape)
    dist.all_gather_into_tensor(whole,piece)
    return ar,piece,whole


def edge(t,dist,src,ref,rank,indices):
    original = sha256(bits(t,src)).hexdigest()
    truth = bits(t,ref)
    full = src.clone()
    dist.all_reduce(full)
    control = bits(t,full)
    data = dict(input=original, capture=sha256(truth).hexdigest(),
                full=sha256(control).hexdigest(), full_vs_capture=difference(control,truth,1),
                pieces=[])
    del full,control
    for i,rows in enumerate(indices):
        regular = i<2
        order = t.tensor(rows,device=src.device,dtype=t.long)
        a,b,c = collect(t,dist,src,order,regular)
        ar = bits(t,a)
        gold = truth[rows]
        record = dict(index=i, rows=len(rows), ar=sha256(ar).hexdigest(),
                      ar_vs_capture=difference(ar,gold,12 if regular else 1))
        if regular:
            local,joined = bits(t,b),bits(t,c)
            shard = slice(rank*len(local),(rank+1)*len(local))
            record.update(rs=sha256(local).hexdigest(), ag=sha256(joined).hexdigest(),
                          shards=[sha256(z).hexdigest() for z in joined.reshape(4,len(local),WIDTH)],
                          rs_vs_ar=difference(local,ar[shard],3),
                          ag_vs_ar=difference(joined,ar,12),
                          ag_vs_capture=difference(joined,gold,12))
            del local,joined
        data["pieces"].append(record)
        del ar,gold,a,b,c
    check(sha256(bits(t,src)).hexdigest()==original, "capture mutation")
    return data


def run(root,out,pin):
    rank = int(os.environ["RANK"])
    check(out==Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve()/"results" and rank in range(4)
          and int(os.environ["LOCAL_RANK"])==rank and os.environ["WORLD_SIZE"]=="4"
          and os.environ["LOCAL_WORLD_SIZE"]=="4" and os.getenv("TORCHELASTIC_RESTART_COUNT")=="0",
          "worker scope")
    ti.private(out)
    cfg = plan(root,rank)
    check(cfg["pin"]==pin and version("torch-npu")==NPU, "frozen plan or runtime")
    for key,value in cfg["env"].items():
        if key in ("ASCEND_RT_VISIBLE_DEVICES","HCCL_DETERMINISTIC"):
            check(os.getenv(key)==value, "owner environment")
        elif value is None:
            os.environ.pop(key,None)
        else:
            os.environ[key]=value
    import torch as t
    import torch_npu  # noqa: F401
    from torch import distributed as dist
    t.set_num_threads(1)
    t.npu.set_device(rank)
    check(tc.physical(rank)==rank+2 and t.npu.current_device()==rank, "mapping")
    doc = dict(rank=rank,physical=rank+2,pid=os.getpid(),pin=pin,torch=str(t.__version__),
               torch_npu=NPU,backend="hccl",frames=[])
    dist.init_process_group("hccl",init_method="env://",timeout=timedelta(seconds=150))
    try:
        doc["env"] = {k:os.getenv(k) for k in tc.ENV}
        check(doc["env"]==cfg["env"] and dist.get_backend()=="hccl"
              and dist.get_world_size()==4 and dist.get_rank()==rank, "process group")
        with t.no_grad():
            for f in cfg["capture"]["frames"]:
                d = ti.load(root,rank,f["step"],f["metadata"][rank])
                indices = parts(f["rows"])
                rec = {src:edge(t,dist,d[src],d[dst],rank,indices) for src,dst in EDGES}
                doc["frames"].append(dict(step=f["step"],edges=rec))
                del d
    finally:
        dist.destroy_process_group()
    with (out/f"rank-{rank}.json").open("x") as fp:
        json.dump(doc,fp,sort_keys=True,allow_nan=False)


def pins(root,cfg):
    source = {}
    for f in cfg["capture"]["frames"]:
        for r,h in enumerate(f["metadata"]):
            raw = (root/ti.PLUGIN/f"rank-{r}"/(str(f["step"])+".json")).read_bytes()
            check(sha256(raw).hexdigest()==h, "frozen metadata")
            for key,info in json.loads(raw)["tensors"].items():
                source[f["step"],r,key] = info["sha256"]
    return source

def inspect(cfg,docs,source):
    check(len(docs)==4 and len({d["pid"] for d in docs})==4 and
          len({d["torch"] for d in docs})==1, "worker count")
    for r,d in enumerate(docs):
        check((d["rank"],d["physical"],d["pin"],d["env"])==(r,r+2,cfg["pin"],cfg["env"])
              and d["backend"]=="hccl" and d["torch_npu"]==NPU and d["pid"]>0
              and [f["step"] for f in d["frames"]]==[s for s,_,_ in GEOM], "worker identity")
    results,failures,totals = [],[],{}
    def valid(h):
        check(re.fullmatch("[0-9a-f]{64}",h), "digest")
    def verify(pair,size,count,kind,piece,equal):
        n,j,z = pair["words"],pair["first"],pair["zones"]
        block = size*WIDTH//count
        check(len(z)==count and all(type(v) is int and 0<=v<=block for v in z) and
              type(n) is int and type(j) is int and sum(z)==n and
              (equal is None or equal==(n==0)), "invalid counts")
        if n:
            start = next(i for i,v in enumerate(z) if v)
            check(start*block<=j<=(start+1)*block-z[start], "offset")
            failures.append(dict(step=step,edge=src,piece=piece,kind=kind,**pair))
        else:
            check(j==-1, "zero offset")
        q = totals.setdefault(kind,dict(checks=0,failed=0,words=0,examined=0))
        q["checks"]+=1
        q["failed"]+=int(bool(n))
        q["words"]+=n
        q["examined"]+=size*WIDTH

    for j,(step,layer,n) in enumerate(GEOM):
        arms = [doc["frames"][j]["edges"] for doc in docs]
        check(all(set(x)==set(dict(EDGES)) for x in arms), "missing edge")
        for src,dst in EDGES:
            group = [a[src] for a in arms]
            v = group[0]
            for r,x in enumerate(group):
                check(x["input"]==source[step,r,src] and x["capture"]==source[step,r,dst]
                      and x["capture"]==v["capture"] and x["full"]==v["full"]
                      and x["full_vs_capture"]==v["full_vs_capture"] and len(x["pieces"])==3,
                      "reference binding or native rank mismatch")
            valid(v["full"])
            verify(v["full_vs_capture"],n,1,"full_vs_capture",-1,v["full"]==v["capture"])
            for i,rows in enumerate(parts(n)):
                length = len(rows)
                p = [x["pieces"][i] for x in group]
                a = p[0]
                shared = {"index","rows","ar","ar_vs_capture"}
                if i<2:
                    shared.update(("shards","ag","ag_vs_ar","ag_vs_capture"))
                keys = shared|({"rs","rs_vs_ar"} if i<2 else set())
                check(all(set(b)==keys and all(b[k]==a[k] for k in shared) for b in p)
                      and (a["index"],a["rows"])==(i,length), "piece rank mismatch")
                valid(a["ar"])
                verify(a["ar_vs_capture"],length,12 if i<2 else 1,"ar_vs_capture",i,None)
                if i==2:
                    continue
                valid(a["ag"])
                check(a["shards"]==[b["rs"] for b in p], "all-gather shard order")
                verify(a["ag_vs_ar"],length,12,"ag_vs_ar",i,a["ar"]==a["ag"])
                verify(a["ag_vs_capture"],length,12,"ag_vs_capture",i,None)
                if not a["ar_vs_capture"]["words"]:
                    check(a["ag_vs_capture"]==a["ag_vs_ar"], "inconsistent reference")
                for rank,b in enumerate(p):
                    valid(b["rs"])
                    local = b["rs_vs_ar"]
                    check(local["zones"]==a["ag_vs_ar"]["zones"][3*rank:3*rank+3],
                          "RS and AG differ")
                    verify(local,length//4,3,"rs_vs_ar",i,None)
            results.append(dict(step=step,edge=src,layer=layer,full=v["full"],
                                pieces=[{k:b[k] for k in b if k not in ("rs","rs_vs_ar")}
                                        for b in v["pieces"]]))
    checks = sum(q["checks"] for q in totals.values())
    check(checks==128, "incomplete comparisons")
    passed = not failures
    controls = not (totals["ar_vs_capture"]["failed"] or totals["full_vs_capture"]["failed"])
    return dict(config=cfg,frames=results,checks=checks,totals=totals,failures=failures,
                controls_exact=controls,all_exact=passed,eligible_for_norm_probe=passed,
                torch=docs[0]["torch"],formal=False,performance=False,service=False,
                unique_comparisons="replicated values counted once, RS local quarters counted separately")


def audit(root,out,pin):
    cfg = plan(root)
    check(cfg["pin"]==pin and (out.parent/"exit_code").read_text().strip()=="0","owner or plan")
    ti.private(out)
    paths = [out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and not any(p.is_symlink() for p in paths),"files")
    data = [p.read_bytes() for p in paths]
    result = inspect(cfg,[json.loads(b) for b in data],pins(root,cfg))
    result.update(rank_files=[sha256(b).hexdigest() for b in data])
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("candidate",type=Path)
    cli.add_argument("results",type=Path,nargs="?")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--pin")
    opt = cli.parse_args()
    if opt.out:
        check(opt.pin and not opt.results,"frozen plan required")
        run(opt.candidate,opt.out,opt.pin)
    else:
        check(bool(opt.results)==bool(opt.pin),"audit plan")
        obj = audit(opt.candidate,opt.results,opt.pin) if opt.results else plan(opt.candidate)
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
        if opt.results and not obj["all_exact"]:
            raise SystemExit(2)

"""First-layer BF16 placement diagnostic. Only MAIN may launch run.

plan --helpers D/pressure02 --control FREE_A32 --candidate FREE_C32
Optional --q64-geometry JSON --control64 A64 --candidate64 C64 --frozen FILE
--coverage-pin SHA [--ordered64 R64]. Check and audit take --plan FILE --pin SHA,
audit also takes --out OWNER/results [--receipt SHA of OWNER.evidence].

Same prompt rows, no token feedback. Full original chunks are projected once at
each observed worker offset and height. On intersections we independently repeat
BA using one and the same RMSNorm input in A, C and a single-factor bridge.
No HCCL, cache reconstruction, recurrence, policy change or timing claim.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace as NS

import embed24 as emb
import tw_capture
from embed24 import check

HERE=Path(__file__).resolve().parent
SIDES=("A","C")
LENGTHS={32768:("request-20",16128),65536:("request-13",0)}
PINS={"geometry27.py":"631573df08b537d53b87494426f68ad352d154b4b3319d41ecb8c2fe9d0fd3a1",
      "q32free27.py":"96ae7530729903cf3de0df3ad75788c85f0bf55ffc78e61ba3f9122221e549e7",
      "embed24.py":"c01846ec5ede977e71b98e2070a039be397fb7886088befa4e1a1f065a2dc316",
      "tw_capture.py":"ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000",
      "strict24.py":"8871fa28420ca979d88b0dce379f5d310f7560de78a91e70b2cbfd83c99e8232",
      "q64_audit.py":"4d91224c28c40eee0e5d59e54bf9ad5aa157847ddef361b8bb9f7625a2f547e4"}
G64="7371e986b5e7ee17f0c74ba33e8a7bd5b877e216ac28e2c57b6b309e43e6e26c"
WIDTH={"norm_in":5120,"qkv":2560,"z":1536,"ba":24}
PAIRS={"norm_in":("A.norm_in","C.norm_in"),"qkv":("A.qkv","C.qkv"),
       "z":("A.z","C.z"),"ba":("A.ba","C.ba"),"repeat_A":("A.ba","fixed_A"),
       "repeat_C":("C.ba","fixed_C"),"repeat_bridge":("bridge","bridge2"),
       "fixed_ba":("fixed_A","fixed_C")}


def identity(x):
    return sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def sources(long):
    checks=dict(PINS)
    if long:
        checks["geom64_27.py"]=G64
    for name in ("place27.py","place27_owner.sh"):
        checks[name]=tw_capture.sha(HERE/name)
    check(all(tw_capture.sha(HERE/k)==h for k,h in checks.items()),"source drift")
    return checks


def splits(chunks,cached,length):
    """Split only the comparison. Never reset a side's offset at a foreign cut."""
    bounds={cached,length}
    for side in SIDES:
        end=cached
        for c in chunks[side]:
            start,n,d,m=(c[k] for k in ("start","q","offset","total"))
            check(all(type(x) is int for x in (start,n,d,m)) and start==end and n>0
                  and 0<=d and d+n<=m<=8064 and start+n<=length,"chunk boundary")
            end+=n
            bounds.add(end)
        check(end==length,"incomplete prefill")
    ranges=[]
    points=sorted(bounds)
    for lo,hi in zip(points,points[1:]):
        loc={}
        for side in SIDES:
            i,c=next((i,c) for i,c in enumerate(chunks[side])
                     if c["start"]<=lo and hi<=c["start"]+c["q"])
            loc[side]=dict(chunk=i,offset=c["offset"]+lo-c["start"],total=c["total"])
        low,high=sorted(SIDES,key=lambda s:loc[s]["total"])
        # Change only M at the shorter side's offset. Change only offset at the larger M.
        cross=dict(offset=loc[low]["offset"],total=loc[high]["total"])
        ranges.append(dict(start=lo,end=hi,loc=loc,shorter=low,bridge=cross))
    return ranges


def inputs(case):
    paths=[Path(v) for v in case["requests"]]
    check(len(paths)==2 and paths[0]!=paths[1],"independent input files")
    raw=[f.read_bytes() for f in paths]
    check(raw[0]==raw[1] and sha256(raw[0]).hexdigest()==case["request_sha256"],"payload drift")
    prompt=json.loads(raw[0])["prompt"]
    check(len(prompt)==case["length"] and all(type(i) is int and 0<=i<emb.VOCAB
          for i in prompt),"prompt ABI")
    return prompt


def freeze(doc,a,c):
    length=doc["length"]
    key,cached=LENGTHS[length]
    arms=doc["arms"] if length==32768 else doc
    chunks={}
    for side in SIDES:
        if length==32768:
            check(doc["target"]==key and arms[side]["cached"]==cached,"APC mismatch")
            cols=[dict(x,offset=x["begin_row"]) for x in arms[side]["blocks"]]
        else:
            check(doc["request"]==key,"Q64 focus")
            cols=arms[side]["chunks"]
        chunks[side]=[{k:v[k] for k in ("start","q","offset","total","step","slot")} for v in cols]
    paths=[x/y/"client"/key/"request.json" for x,y in ((a,"Aobs"),(c,"Bobs"))]
    case=dict(key=key,length=length,cached=cached,chunks=chunks,
              rows=splits(chunks,cached,length),requests=list(map(str,paths)),
              request_sha256=tw_capture.sha(paths[0]),geometry_pin=identity(doc))
    inputs(case)
    return case


def plan(o):
    check(o.helpers and o.control and o.candidate,"free owners required")
    src=sources(bool(o.q64_geometry))
    import geometry27
    import strict24
    doc=geometry27.audit(o.helpers,o.control,o.candidate)
    cases=[freeze(doc,o.control,o.candidate)]
    if o.q64_geometry:
        check(o.control64 and o.candidate64 and o.frozen and o.coverage_pin,"Q64 provenance")
        import geom64_27 as g
        full=g.audit(NS(helpers=o.helpers,control=o.control64,candidate=o.candidate64,
                        frozen=o.frozen,coverage_pin=o.coverage_pin,ordered=o.ordered64))
        check(identity(full)==identity(json.loads(o.q64_geometry.read_bytes())),"Q64 report drift")
        cases.append(freeze(full,o.control64,o.candidate64))
    else:
        check(not any((o.control64,o.candidate64,o.ordered64,o.frozen,o.coverage_pin)),"missing Q64 report")
    info=emb._ranges(emb.MODEL)
    cfg=dict(cases=cases,sources=src,model_index=emb.INDEX,
             weights=[strict24.weight_hashes(info,i) for i in range(4)],
             layer=0,tp=4,other_rows="zero embeddings",formal=False,
             projection_only=True,causal_attribution=False)
    return dict(cfg,pin=identity(cfg))


def load_plan(path,pin):
    cfg=json.loads(path.read_bytes())
    check(cfg.pop("pin")==pin==identity(cfg),"plan pin")
    cases=cfg["cases"]
    check([c["length"] for c in cases] in ([32768],[32768,65536]) and
          cfg["sources"]==sources(len(cases)==2) and cfg["model_index"]==emb.INDEX,"plan scope")
    for case in cases:
        check((case["key"],case["cached"])==LENGTHS[case["length"]] and
              case["rows"]==splits(case["chunks"],case["cached"],case["length"]),"geometry drift")
        inputs(case)
    return cfg


def pairs(row):
    low="fixed_"+row["shorter"]
    high="fixed_C" if low=="fixed_A" else "fixed_A"
    return dict(PAIRS,height_only=(low,"bridge"),offset_only=("bridge",high))


def bits(t,x,n,width):
    check(x.dtype==t.bfloat16 and tuple(x.shape)==(n,width),"BF16 projection ABI")
    data=x.detach().cpu().contiguous().view(t.int16).numpy().view("uint16")
    check(not ((data & 0x7f80)==0x7f80).any(),"nonfinite projection")
    return data


def difference(a,b,start):
    """Compare raw BF16 words, including signed zeros. Positions are prompt absolute."""
    import numpy as np
    check(a.shape==b.shape and a.ndim==2 and a.dtype==b.dtype==np.uint16,"word extent")
    mask=a!=b
    n=int(mask.sum())
    if not n:
        return dict(values=0,rows=0,first=None)
    i,j=divmod(int(mask.argmax()),a.shape[1])
    return dict(values=n,rows=int(mask.any(axis=1).sum()),first=[start+i,j])


def project(m,case,prompt,row,cache):
    res={}
    for side in SIDES:
        i=row["loc"][side]["chunk"]
        block=case["chunks"][side][i]
        start,q=block["start"],block["q"]
        if side not in cache or cache[side][0]!=i:
            orig=m.project(prompt[start:start+q],offset=block["offset"],total=block["total"])
            cache[side]=(i,orig)
        cut=slice(row["start"]-start,row["end"]-start)
        res[side]={k:cache[side][1][k][cut] for k in WIDTH}
    return res


def fixed(m,norm,g):
    d,M=g["offset"],g["total"]
    n=len(norm)
    check(0<=d and d+n<=M<=8064,"BA geometry")
    x=norm.new_zeros((M,emb.HIDDEN))
    x[d:d+n].copy_(norm)
    return m.gemm(x,m.weights["ba"],None)[d:d+n]


def probe(t,m,case,prompt,row,cache):
    z=project(m,case,prompt,row,cache)
    n=row["end"]-row["start"]
    hashes={}
    delta={}
    controls={}
    for k,width in WIDTH.items():
        a,b=[bits(t,z[s][k],n,width) for s in SIDES]
        for s,x in zip(SIDES,(a,b)):
            hashes[s+"."+k]=sha256(memoryview(x).cast("B")).hexdigest()
        delta[k]=difference(a,b,row["start"])
        if k=="ba":
            controls.update({"A.ba":a,"C.ba":b})
    norm=z["A"]["norm_in"].contiguous()
    for name,g in (("fixed_A",row["loc"]["A"]),("bridge",row["bridge"]),
                   ("fixed_C",row["loc"]["C"]),("bridge2",row["bridge"])):
        x=bits(t,fixed(m,norm,g),n,24)
        controls[name]=x
        hashes[name]=sha256(memoryview(x).cast("B")).hexdigest()
    for k,(left,right) in pairs(row).items():
        if k not in WIDTH:
            delta[k]=difference(controls[left],controls[right],row["start"])
    return dict(row=row,hashes=hashes,delta=delta)


def run(o):
    cfg=load_plan(o.plan,o.pin)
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
        print(json.dumps(head,sort_keys=True),file=log)
        for case in cfg["cases"]:
            prompt=inputs(case)
            cache={}
            for row in case["rows"]:
                evt=probe(t,m,case,prompt,row,cache)
                print(json.dumps(dict(evt,length=case["length"]),sort_keys=True),file=log)


def validate(event,row):
    h,d=event["hashes"],event["delta"]
    paths=pairs(row)
    check(event["row"]==row and set(d)==set(paths) and set(h)=={k for v in paths.values() for k in v}
          and all(re.fullmatch("[0-9a-f]{64}",v) for v in h.values()),"event schema")
    for k,(a,b) in paths.items():
        word=d[k]
        v,r,pos=(word[x] for x in ("values","rows","first"))
        width=WIDTH.get(k,24)
        check(type(v) is type(r) is int and 0<=r<=v<=r*width and r<=row["end"]-row["start"]
              and (h[a]==h[b])==(v==0)==(pos is None),"digest vs word count")
        if pos is not None:
            i,j=pos
            check(type(i) is type(j) is int and row["start"]<=i<=row["end"]-r and
                  0<=j<width,"first logical position")
    stable=all(not d[k]["values"] for k in ("repeat_A","repeat_C","repeat_bridge","norm_in"))
    if stable:
        check(d["ba"]==d["fixed_ba"],"repeat delta")
        loc=row["loc"]
        for key,field in (("height_only","total"),("offset_only","offset")):
            if loc["A"][field]==loc["C"][field] and d[key]["values"]:
                stable=False
    return stable


def summarize(events):
    fields=events[0]["delta"]
    out={}
    for k in fields:
        vals=[x["delta"][k] for x in events]
        out[k]=dict(values=sum(v["values"] for v in vals),rows=sum(v["rows"] for v in vals),
                    first=next((v["first"] for v in vals if v["first"] is not None),None))
    return out


def check_head(h,rank,pin,weights):
    m=h["model"]
    check(h["pin"]==pin and h["rank"]==rank and h["physical"]==rank+2 and
          type(h["worker"]) is int and h["worker"]>0 and m["index"]==emb.INDEX and
          m["rank"]==rank and m["tp"]==4 and m["formats"]==dict(norm=2,qkvz=2,ba=2) and
          m["weight_sha256"]==weights and m["eps"]==emb.EPS and
          m["norm"]=="torch.ops._C_ascend.npu_gemma_rms_norm" and
          m["gemm"]=="torch.nn.functional.linear" and m["order"]==["q","k","v","z","b","a"],
          "worker binding")


def audit(o):
    import q64_audit as qa
    import strict24
    cfg=load_plan(o.plan,o.pin)
    root=o.out.parent
    qa.closed(root)
    manifest=HERE/(root.name+".evidence")
    receipt=tw_capture.sha(manifest)
    check(not manifest.is_symlink() and (o.receipt is None or o.receipt==receipt),"receipt")
    qa.check_list(root,manifest,full=True)
    check(o.out.name=="results" and {x.name for x in o.out.iterdir()}==
          {f"rank-{i}.jsonl" for i in range(4)} and not any(p.is_symlink() for p in root.rglob("*")),
          "worker inventory")
    info=emb._ranges(emb.MODEL)
    records={case["key"]:[] for case in cfg["cases"]}
    paths={}
    pids=set()
    versions=set()
    expected=[(c["length"],r) for c in cfg["cases"] for r in c["rows"]]
    norm_ref=None
    for rank in range(4):
        path=o.out/f"rank-{rank}.jsonl"
        paths[path.name]=tw_capture.sha(path)
        h,*events=map(json.loads,path.read_bytes().splitlines())
        check_head(h,rank,o.pin,cfg["weights"][rank])
        check(strict24.weight_hashes(info,rank)==cfg["weights"][rank] and
              [(x["length"],x["row"]) for x in events]==expected,"rank inventory or shard drift")
        pids.add(h["worker"])
        versions.add((h["torch"],h["torch_npu"]))
        norm=[(v["hashes"]["A.norm_in"],v["hashes"]["C.norm_in"]) for v in events]
        check(norm_ref is None or norm==norm_ref,"rank embedding or norm disagreement")
        norm_ref=norm
        for case in cfg["cases"]:
            items=[x for x in events if x["length"]==case["length"]]
            segments=[]
            for row,evt in zip(case["rows"],items):
                stable=validate(evt,row)
                segments.append(dict(row=row,controls_stable=stable,delta=evt["delta"]))
            records[case["key"]].append(dict(rank=rank,physical=rank+2,summary=summarize(items),
                        controls_stable=all(v["controls_stable"] for v in segments),segments=segments))
    check(len(pids)==4 and len(versions)==1,"rank isolation")
    summary={}
    for case in cfg["cases"]:
        key=case["key"]
        ranks=records[key]
        firsts=[[*r["summary"]["ba"]["first"][:1],r["rank"],r["summary"]["ba"]["first"][1]]
                for r in ranks if r["summary"]["ba"]["values"]]
        stable=all(r["controls_stable"] for r in ranks)
        totals={k:sum(r["summary"][k]["values"] for r in ranks) for k in ranks[0]["summary"]}
        summary[key]=dict(cached=case["cached"],tested_positions=case["length"]-case["cached"],
                          segments=len(case["rows"]),controls_stable=stable,
                          first_ba_position_rank_column=min(firsts,default=None),words_different=totals,
                          offset_sensitive=bool(totals["offset_only"]) if stable else None,
                          height_sensitive=bool(totals["height_only"]) if stable else None)
    return dict(summary=summary,ranks=records,worker_sha256=paths,pin=o.pin,receipt=receipt,
                versions=next(iter(versions)),formal=False,numerical_gate_passed=False,
                causal_attribution=False,service_ba_captured=False,projection_only=True,
                notes=["First coordinates are zero-based absolute prompt positions and rank-local columns.",
                       "BF16 word counts include signed zero. Row counts are per rank.",
                       "Offset contrast at larger M, height contrast at shorter M side offset.",
                       "Other rows are zero controls. Unpadded worker geometry is a hypothesis.",
                       "No cache state, HCCL, GDN recurrence or emitted token was simulated."])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","check","run","audit"))
    for name in ("helpers","control","candidate","control64","candidate64","ordered64","frozen",
                 "q64-geometry","plan","out"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True))
    for name in ("pin","receipt","coverage-pin"):
        cli.add_argument("--"+name)
    o=cli.parse_args()
    if o.action=="run":
        run(o)
    elif o.action=="check":
        load_plan(o.plan,o.pin)
    else:
        doc=plan(o) if o.action=="plan" else audit(o)
        print(json.dumps(doc,sort_keys=True,allow_nan=False))

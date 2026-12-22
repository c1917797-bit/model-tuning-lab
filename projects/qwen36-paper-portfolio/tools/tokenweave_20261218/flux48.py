"""S48 real TP4 boundary test of a fused MM+SUM under the original BF16 rule.

The existing Ascend op, not a reconstruction of FLUX GPU instructions, is
compared with the capture and separate GEMM + HCCL on identical rows.
Neither speed nor the complete forward can be inferred from this screen.
"""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAMES = [(17,3,7184),(35,2,7200),(48,19,7722),(55,14,7218)]
PROJECTIONS = {"o":("x","wo","ar1"), "down":("act","wd","ar2")}
REPEATS = 2


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def cuts(n):
    k = (n+576)//1152*384
    check(n in [z[2] for z in FRAMES] and k in (2304,2688), "row policy")
    return {"whole":[n],"pieces":[k,k,n-2*k]}


def plan(root, rank=None):
    import xy23 as xy
    base, frames = xy.plan(root,rank)
    check(xy.FRAMES == FRAMES and base["plan_sha"]==xy.base.CAPTURE, "wrong mixed captures")
    check(all(base["layouts"][str(n)]["A"]["pieces"]==cuts(n)["pieces"]
              for _,_,n in FRAMES),"ALT split")
    cfg = dict(stage="flux48", sources={f:xy.sha(HERE/f) for f in ("flux48.py","flux48_owner.sh")},
               prior=base["pin"], capture=base["plan_sha"], shapes=[list(z) for z in FRAMES],
               dtype="bfloat16", physical=[2,3,4,5], ranks=4, repeats=REPEATS,
               target="npu_mm_all_reduce_base", reduce="sum", layout="captured ND",
               projections=PROJECTIONS, schedules=["whole","pieces"], deterministic=True,
               performance=False, admission=False)
    cfg["pin"]=xy.identity(cfg)
    return cfg,frames


def diff(t, value, ref):
    check(value.dtype == ref.dtype == t.bfloat16 and value.shape==ref.shape
          and value.device==ref.device, "comparison geometry")
    finite = bool(t.isfinite(value).all().item() and t.isfinite(ref).all().item())
    changes = value.view(t.int16) != ref.view(t.int16)
    return [int(changes.sum().item()), int(changes.any(dim=1).sum().item()), finite]


def test_frame(t, dist, d, stream, norm):
    import torch_npu as npu
    import xy23 as xy
    from torch.distributed.distributed_c10d import _get_default_group
    pg = _get_default_group()
    rank = dist.get_rank()
    comm = pg._get_backend(t.device("npu")).get_hccl_comm_name(rank)
    check(isinstance(comm,str) and comm and dist.get_world_size()==4,"communicator")
    n = len(d["x"])
    flow=xy.deployed()
    layout=xy.layout(flow,n)["A"]
    idx,_=flow.indices(t,d["x"].device,n,layout["k"])
    check(sorted(idx.cpu().tolist())==list(range(n)),"bijection")
    records=[]
    for op,(x,w,ref) in PROJECTIONS.items():
        check(npu.get_npu_format(d[w])==2 and d[w].is_contiguous()
              and d[w].dtype==t.bfloat16, "ND weight")
        for mode,heights in cuts(n).items():
            start=0
            for part,height in enumerate(heights):
                select=idx[start:start+height]
                def pick(name):
                    return d[name] if mode=="whole" else t.index_select(d[name],0,select)
                a,weight=pick(x),d[w]
                local_ref,reduce_ref=pick(op),pick(ref)
                check(a.is_contiguous() and a.dtype==t.bfloat16 and a.shape[0]==height
                      and a.shape[1]==weight.shape[1] and weight.shape[0]==5120, "source")
                sep=t.nn.functional.linear(a,weight)
                local=diff(t,sep,local_ref)
                dist.all_reduce(sep)
                control=diff(t,sep,reduce_ref)
                entry=dict(op=op,mode=mode,part=part,rows=height,local=local,control=control,
                           fused=[],repeat=None)
                prev=None
                for attempt in range(REPEATS):
                    fused=npu.npu_mm_all_reduce_base(a,weight.t(),comm,reduce_op="sum")
                    t.npu.synchronize()
                    entry["fused"].append(diff(t,fused,reduce_ref))
                    if prev is not None:
                        entry["repeat"]=diff(t,fused,prev)
                    prev=fused
                del fused,prev,sep,local_ref,reduce_ref,a
                records.append(entry)
                start+=height
            check(start==n,"row coverage")
    return dict(records=records, trace="paired_boundary", samples=[],complete=True,
                pid=os.getpid(),start_ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]))


def worker(root,out,pin):
    from chain32 import runner, instantiate
    instantiate(runner.run,plan=plan,test_frame=test_frame)(root,out,pin)


def codes(d,n):
    check(type(d)==list and len(d)==3 and type(d[0])==type(d[1])==int and type(d[2])==bool
          and 0<=d[1]<=n and d[1]<=d[0]<=d[1]*5120 and (d[1]==0)==(d[0]==0),
          "count or shape")
    return d == [0,0,True]


def inspect_frame(f,geom):
    step,layer,n = geom
    check((f["step"],f["layer"],f["rows"])==geom and f["trace"]=="paired_boundary"
          and f["complete"] is True and f["samples"]==[], "frame identity")
    expected = [(op,mode,i,height) for op in PROJECTIONS
                for mode,parts in cuts(n).items() for i,height in enumerate(parts)]
    check([(z["op"],z["mode"],z["part"],z["rows"]) for z in f["records"]]==expected,
          "projection inventory")
    for record in f["records"]:
        key=record["op"]+"_"+record["mode"]
        rows=record["rows"]
        ordinary=[codes(record[k],rows) for k in ("local","control")]
        check(len(record["fused"])==REPEATS,"repeat inventory")
        matches=[codes(d,rows) for d in record["fused"]]
        repeat=codes(record["repeat"],rows)
        yield key,dict(comparable=all(ordinary),equal=all(matches) and repeat,stable=repeat,
                       control_mismatches=[record[k][0] for k in ("local","control")],
                       differing_rows=record["fused"][0][1],differing_elements=record["fused"][0][0])


def audit(root,out,pin):
    from chain32 import runner,sha
    cfg,_=plan(root)
    check(cfg["pin"]==pin,"plan changed")
    runner.tw_inputs.private(out)
    paths=[out/("rank-%d.json"%i) for i in range(4)]
    check(set(out.iterdir())==set(paths),"rank inventory")
    groups={}
    owners=[]
    for rank,p in enumerate(paths):
        check(p.is_file() and not p.is_symlink(),"worker record")
        doc=json.loads(p.read_bytes())
        check(doc["config"]==json.loads(json.dumps(cfg)) and (doc["rank"],doc["physical"])==(rank,rank+2)
              and len(doc["frames"])==len(FRAMES),"worker identity")
        ids={(f["pid"],f["start_ticks"]) for f in doc["frames"]}
        check(len(ids)==1 and min(next(iter(ids)))>0,"worker life")
        owners.append(next(iter(ids)))
        for f,geom in zip(doc["frames"],FRAMES):
            for key,summary in inspect_frame(f,geom):
                groups.setdefault(key,[]).append(summary)
    check(len({id[0] for id in owners})==4,"worker reuse")
    result={}
    for key,obs in groups.items():
        control=all(z["comparable"] for z in obs)
        result[key]=dict(cases=len(obs),controls=sum(z["comparable"] for z in obs),
                         matched_both=sum(z["equal"] for z in obs),
                         stable=sum(z["stable"] for z in obs),
                         first_call_changed_rows=sum(z["differing_rows"] for z in obs),
                         first_call_changed_elements=sum(z["differing_elements"] for z in obs),
                         decision="inconclusive_control" if not control else
                                  "eligible_for_separate_chain" if all(z["equal"] for z in obs) else "reject")
    return dict(pin=pin,owner=out.parent.name,processes=owners,hashes={p.name:sha(p) for p in paths},
                checks=result,performance=False,service=False,formal=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("candidate",type=Path)
    cli.add_argument("results",type=Path,nargs="?")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--pin")
    args=cli.parse_args()
    check(not (args.results and args.out) and bool(args.pin)==bool(args.results or args.out),"operation")
    if args.out:
        worker(args.candidate,args.out,args.pin)
    else:
        doc=audit(args.candidate,args.results,args.pin) if args.results else plan(args.candidate)[0]
        print(json.dumps(doc,sort_keys=True,allow_nan=False))
        if args.results and any(x["decision"]!="eligible_for_separate_chain" for x in doc["checks"].values()):
            raise SystemExit(2)

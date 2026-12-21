"""Reject unsafe GateUp ND->NZ replacement before serving.
True prompt activations cropped to other heights test shape sensitivity.
This is not a trace of decoding, a graph, or an end-to-end benchmark.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import weakref

HERE=Path(__file__).resolve().parent
LIB=Path(os.environ["Q38_TW_LIB"]).resolve()
sys.path.insert(0,str(LIB))
import tw_inputs as ti
from tw_inputs import check,identity,sha

SOURCES={"tw_inputs.py":"0a54142db04da63b2f0893ebd1adb17246c3b4ab8b4aaf7195cdd9bb89cae9b4",
         "audit_tw.py":"6bca42626fd70bd0552550e22fc177de6f3fb8e4a273e73477eef469ce24b708",
         "tw_capture.py":"ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000"}
HEIGHTS=tuple(range(1,65))+(96,128,256,512,574,640,1024,1152,1536,1792,2048,2304,2688,3072,3584,4096)
FIELDS=("up","act","down")


def plan(root,rank=None):
    check(Path(ti.__file__).resolve()==LIB/"tw_inputs.py" and
          all(sha(LIB/f)==h for f,h in SOURCES.items()),"frame reader")
    cfg=dict(stage="range28",inputs=ti.plan(root,rank),reader=SOURCES,
             sources={f:sha(HERE/f) for f in ("range28.py","range28_owner.sh")},
             heights=list(HEIGHTS),fields=list(FIELDS),ranks=[2,3,4,5],
             origin="prefix rows of captured norm1, no decode workload",
             full_height=True,weight_only=True)
    cfg["pin"]=identity(cfg)
    return cfg


def compare(t,x,y):
    check(x.shape==y.shape and x.dtype==y.dtype==t.bfloat16,"result")
    a,b=x.cpu().contiguous(),y.cpu().contiguous()
    check(bool(t.isfinite(a).all() and t.isfinite(b).all()),"nonfinite")
    bad=(a.view(t.int16)!=b.view(t.int16)).reshape(-1)
    count=int(bad.sum())
    return [count,int(bad.to(t.uint8).argmax()) if count else -1]


def screen(t,npu,d):
    t.npu.synchronize()
    x=d["norm1"]
    weight=t.nn.Parameter(d.pop("wup"),requires_grad=False)
    check(npu.get_npu_format(weight)==2 and tuple(weight.shape)==(8704,5120),"source")
    p=npu.npu_format_cast(weight.detach(),29)
    check(npu.get_npu_format(p)==29 and p.data_ptr()!=weight.data_ptr(),"inactive NZ")
    check(compare(t,weight,npu.npu_format_cast(p,2))==[0,-1],"weight change")
    def chain(h,w):
        up=t.nn.functional.linear(x[:h],w)
        act=t.ops.npu.npu_swiglu(up)
        down=t.nn.functional.linear(act,d["wd"])
        return (up,act,down)
    heights=HEIGHTS+(len(x),)
    rows=[]
    for i,h in enumerate(heights):
        a,b=(chain(h,w) for w in ((weight,p) if i%2==0 else (p,weight)))
        if i%2:
            a,b=b,a
        if h==len(x):
            check(all(compare(t,r,d[k])==[0,-1] for k,r in zip(FIELDS,a)),"native full")
        rows.append([h]+[compare(t,u,v) for u,v in zip(a,b)])
        del a,b
    # Test Parameter storage replacement, not just a local packed copy.
    old=weight.data_ptr()
    key=id(weight)
    ref=weakref.ref(p)
    weight.data=p
    del p
    check(ref() is None and id(weight)==key and weight.data_ptr()!=old
          and npu.get_npu_format(weight)==29,"parameter replacement")
    switched=[compare(t,r,d[k]) for k,r in zip(FIELDS,chain(len(x),weight))]
    check(switched==rows[-1][1:],"parameter result")
    return dict(rows=rows,switched=switched,original_full_exact=True)


def run(root,out,pin):
    import torch as t
    import torch_npu as npu
    from tw_capture import physical
    rank=int(os.environ["LOCAL_RANK"])
    check(rank==int(os.environ["RANK"]) and int(os.environ["WORLD_SIZE"])==4,"worker")
    t.npu.set_device(rank)
    t.npu.config.allow_internal_format=True
    check(physical(rank)==rank+2,"physical")
    cfg=plan(root,rank)
    check(cfg["pin"]==pin,"plan changed")
    result=[]
    with t.inference_mode():
        for f in cfg["inputs"]["frames"]:
            d=ti.load(root,rank,f["step"],f["metadata"][rank])
            result.append(screen(t,npu,d))
            del d
    with (out/f"rank-{rank}.json").open("x") as fp:
        json.dump(dict(rank=rank,physical=rank+2,config=cfg,frames=result),fp,sort_keys=True)


def audit(root,out,pin):
    cfg=plan(root)
    check(cfg["pin"]==pin and (out.parent/"exit_code").read_text().strip()=="0","owner")
    ti.private(out)
    paths=[out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and not any(p.is_symlink() for p in paths),"files")
    failures=[]
    count=0
    for rank,p in enumerate(paths):
        v=json.loads(p.read_bytes())
        check((rank,rank+2,cfg)==(v["rank"],v["physical"],v["config"]) and len(v["frames"])==4,"binding")
        for f,s in zip(cfg["inputs"]["frames"],v["frames"]):
            check([x[0] for x in s["rows"]]==list(HEIGHTS)+[f["rows"]] and
                  s["original_full_exact"] is True and s["switched"]==s["rows"][-1][1:],"coverage")
            for h,*fields in s["rows"]:
                check(len(fields)==3,"chain")
                for k,width,(n,first) in zip(FIELDS,(8704,4352,5120),fields):
                    check(type(n) is int and type(first) is int and (n==0 and first==-1 or
                          0<n<=h*width and 0<=first<=h*width-n),"count")
                    count+=1
                    if n:
                        failures.append([f["step"],rank,h,k,n,first])
    return dict(config=cfg,rank_files=[sha(p) for p in paths],checks=count,
                failures=failures,all_exact=not failures,decode_executed=False,formal=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--out",type=Path)
    p.add_argument("--pin")
    opt=p.parse_args()
    if opt.out:
        check(opt.pin and not opt.results,"frozen plan required")
        run(opt.candidate,opt.out,opt.pin)
    else:
        check(bool(opt.results)==bool(opt.pin),"audit plan")
        obj=audit(opt.candidate,opt.results,opt.pin) if opt.results else plan(opt.candidate)
        print(json.dumps(obj,sort_keys=True,allow_nan=False))

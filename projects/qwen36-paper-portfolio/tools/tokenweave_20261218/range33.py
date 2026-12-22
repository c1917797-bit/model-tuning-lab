"""BF16 ND versus NZ on four frozen mixed frames, four physical ranks.
No K split, BA intervention, collective, graph, model service or timing.
Plan: range33.py CAPTURE. Audit: range33.py CAPTURE OWNER/results --pin SHA.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import weakref

HERE=Path(__file__).resolve().parent
LIB=Path(os.environ.get("Q38_TW_LIB",HERE)).resolve()
sys.path.insert(0,str(LIB))
import tw_inputs as ti
from tw_inputs import check,identity,sha

SOURCES={"tw_inputs.py":"0a54142db04da63b2f0893ebd1adb17246c3b4ab8b4aaf7195cdd9bb89cae9b4",
         "audit_tw.py":"6bca42626fd70bd0552550e22fc177de6f3fb8e4a273e73477eef469ce24b708",
         "tw_capture.py":"ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000"}
HEIGHTS=tuple(range(1,65))+(96,128,256,512,574,640,1024,1152,1536,1792,2048,2304,2688,3072,3584,4096)
WEIGHTS=("wo","wup","wd","wq")
FIELDS=("o","up","act","down","down_fixed_input","q")
REF=("o","up","act","down","down","q")
ZERO=[0,-1]


def plan(root,rank=None):
    check(all(Path(sys.modules[Path(f).stem].__file__).resolve()==LIB/f and sha(LIB/f)==h
              for f,h in SOURCES.items()),"frame readers")
    inputs=ti.plan(root,rank)
    check([(f["step"],f["layer"]) for f in inputs["frames"]]==list(ti.LAYERS.items())
          and len(inputs["frames"])==4 and all(4096<f["rows"]<=8064 for f in inputs["frames"]),
          "frozen mixed geometry")
    fmts={}
    for f in inputs["frames"]:
        step=f["step"]
        rows=[]
        for r,pin in enumerate(f["metadata"]):
            path=root/ti.PLUGIN/f"rank-{r}"/f"{step}.json"
            raw=path.read_bytes()
            check(not path.is_symlink() and sha256(raw).hexdigest()==pin,"layout manifest")
            meta=json.loads(raw)
            check((meta["step"],meta["rank"],meta["physical"],meta["layer"])==
                  (step,r,r+2,f["layer"]),"manifest identity")
            fmt={k:meta["tensors"][k]["fmt"] for k in WEIGHTS}
            check(all(type(v) is int and v in (2,29) for v in fmt.values()),"unknown layout")
            rows.append(fmt)
        check(len(rows)==4,"layout ranks")
        fmts[str(step)]=rows
    cfg=dict(stage="range33",inputs=inputs,reader=SOURCES,
             sources={f:sha(HERE/f) for f in ("range33.py","range33_owner.sh")},
             heights=list(HEIGHTS),fields=list(FIELDS),ranks=[2,3,4,5],
             captured=fmts,control="ND",candidate="NZ",weights=list(WEIGHTS),
             origin="prefix rows of captured x/norm1/act/norm2, not decode",
             full_height=True,weight_only=True,ba_executed=False,collectives=False,
             formal=False,decode_executed=False)
    cfg["pin"]=identity(cfg)
    return cfg


def compare(t,x,y):
    import numpy as np
    check(x.shape==y.shape and x.dtype==y.dtype==t.bfloat16,"result")
    a,b=[z.detach().cpu().contiguous().view(t.int16).numpy().view(np.uint16).reshape(-1)
         for z in (x,y)]
    count,first=0,-1
    for start in range(0,len(a),1<<20):
        u,v=a[start:start+(1<<20)],b[start:start+(1<<20)]
        check(not np.any((u&0x7f80)==0x7f80) and not np.any((v&0x7f80)==0x7f80),"nonfinite")
        bad=u!=v
        n=int(np.count_nonzero(bad))
        if n and first<0:
            first=start+int(bad.argmax())
        count+=n
    return [count,first]


def chain(t,d,h,weights):
    linear=t.nn.functional.linear
    o=linear(d["x"][:h],weights["wo"])
    up=linear(d["norm1"][:h],weights["wup"])
    act=t.ops.npu.npu_swiglu(up)
    down=linear(act,weights["wd"])
    alone=linear(d["act"][:h],weights["wd"])
    q=linear(d["norm2"][:h],weights["wq"])
    return (o,up,act,down,alone,q)


def pack(t,npu,d,shapes,formats):
    params={}
    packed={}
    for k in WEIGHTS:
        x=d[k]
        check(list(x.shape)==shapes[k] and x.dtype==t.bfloat16 and
              npu.get_npu_format(x)==formats[k] in (2,29),"source "+k)
        nd=x if formats[k]==2 else npu.npu_format_cast(x,2)
        params[k]=t.nn.Parameter(nd,requires_grad=False)
        p=npu.npu_format_cast(params[k].detach(),29)
        back=npu.npu_format_cast(p,2)
        check(npu.get_npu_format(params[k])==npu.get_npu_format(back)==2 and
              npu.get_npu_format(p)==29 and p.data_ptr()!=params[k].data_ptr() and
              compare(t,params[k],back)==ZERO,"roundtrip "+k)
        packed[k]=p
    return params,packed


def switch(npu,params,packed):
    for k in WEIGHTS:
        w=params[k]
        p=packed.pop(k)
        before,key,after=w.data_ptr(),id(w),p.data_ptr()
        ref=weakref.ref(p)
        w.data=p
        del p
        check(ref() is None and id(params[k])==key and before!=w.data_ptr()==after
              and npu.get_npu_format(w)==29,"parameter replacement "+k)
    check(not packed,"missing parameter")


def screen(t,npu,d,frame,formats):
    t.npu.synchronize()
    n=frame["rows"]
    shapes=ti.shapes(n,frame["layer"])
    check(all(list(d[k].shape)==v and d[k].dtype==t.bfloat16 for k,v in shapes.items()),
          "input geometry")
    params,packed=pack(t,npu,d,shapes,formats)
    captured=tuple(d[k] for k in REF)
    def diffs(a,b):
        check(len(a)==len(b)==len(FIELDS),"field count")
        return [compare(t,x,y) for x,y in zip(a,b)]
    original=diffs(chain(t,d,n,d),captured)
    rows=[]
    for i,h in enumerate(HEIGHTS+(n,)):
        a,b=(chain(t,d,h,weights) for weights in ((params,packed) if i%2==0 else (packed,params)))
        if i%2:
            a,b=b,a
        if h==n:
            nd,nz=diffs(a,captured),diffs(b,captured)
        rows.append([h]+diffs(a,b))
        del a,b
    switch(npu,params,packed)
    switched=diffs(chain(t,d,n,params),captured)
    return dict(step=frame["step"],layer=frame["layer"],formats=formats,rows=rows,
                captured_full=original,nd_full=nd,nz_full=nz,switched=switched,
                roundtrips=len(WEIGHTS),parameter_replacements=len(WEIGHTS))


def run(root,out,pin):
    import torch as t
    import torch_npu as npu
    from tw_capture import physical
    rank=int(os.environ["LOCAL_RANK"])
    check(rank==int(os.environ["RANK"]) and int(os.environ["WORLD_SIZE"])==4 and rank in range(4),
          "worker")
    check(out==Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve()/"results","owner")
    ti.private(out)
    t.set_num_threads(1)
    t.npu.set_device(rank)
    t.npu.config.allow_internal_format=True
    check(physical(rank)==rank+2 and t.npu.current_device()==rank,"physical")
    cfg=plan(root,rank)
    check(cfg["pin"]==pin,"plan changed")
    result=[]
    with t.inference_mode():
        for f in cfg["inputs"]["frames"]:
            d=ti.load(root,rank,f["step"],f["metadata"][rank])
            result.append(screen(t,npu,d,f,cfg["captured"][str(f["step"])][rank]))
            del d
    with (out/f"rank-{rank}.json").open("x") as fp:
        json.dump(dict(rank=rank,physical=rank+2,config=cfg,frames=result,
                       versions=[t.__version__,npu.__version__]),fp,sort_keys=True,allow_nan=False)


def inspect(cfg,docs):
    failures=[]
    totals={"nd_vs_nz":0,"captured_full":0,"nd_full":0,"nz_full":0,"switched":0}
    check(len(docs)==4,"workers")
    for rank,v in enumerate(docs):
        check((rank,rank+2,cfg)==(v["rank"],v["physical"],v["config"]) and len(v["frames"])==4
              and v["versions"]==docs[0]["versions"] and len(v["versions"])==2,"binding")
        for f,s in zip(cfg["inputs"]["frames"],v["frames"]):
            check((s["step"],s["layer"])==(f["step"],f["layer"]) and
                  s["formats"]==cfg["captured"][str(f["step"])][rank] and
                  s["roundtrips"]==s["parameter_replacements"]==4 and
                  [x[0] for x in s["rows"]]==list(HEIGHTS)+[f["rows"]],"coverage")
            shapes=ti.shapes(f["rows"],f["layer"])
            def verify(kind,h,fields):
                check(len(fields)==len(FIELDS),"chain")
                for k,ref,pair in zip(FIELDS,REF,fields):
                    n,first=pair
                    bound=h*shapes[ref][1]
                    check(type(n) is int and type(first) is int and (n==0 and first==-1 or
                          0<n<=bound and 0<=first<=bound-n),"count")
                    totals[kind]+=1
                    if n:
                        failures.append([f["step"],rank,h,k,n,first,kind])
            for h,*fields in s["rows"]:
                verify("nd_vs_nz",h,fields)
            for k in ("captured_full","nd_full","nz_full","switched"):
                verify(k,f["rows"],s[k])
            check(s["switched"]==s["nz_full"],"parameter result")
    check(totals["nd_vs_nz"]==4*4*81*6 and sum(totals.values())==8160,"pressure coverage")
    return dict(config=cfg,versions=docs[0]["versions"],checks=totals["nd_vs_nz"],totals=totals,
                failures=failures,all_exact=not failures,decode_executed=False,formal=False,
                roundtrips=64,parameter_replacements=64)


def audit(root,out,pin):
    cfg=plan(root)
    check(cfg["pin"]==pin and (out.parent/"exit_code").read_text().strip()=="0","owner")
    ti.private(out)
    paths=[out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and not any(p.is_symlink() for p in paths),"files")
    result=inspect(cfg,[json.loads(p.read_bytes()) for p in paths])
    result.update(rank_files=[sha(p) for p in paths])
    return result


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
        if opt.results and not obj["all_exact"]:
            raise SystemExit(2)

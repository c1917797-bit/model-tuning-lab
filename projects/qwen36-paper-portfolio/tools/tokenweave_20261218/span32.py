"""Symmetric original and woven service sampling, no performance claim."""
import json
import math
import sys
from pathlib import Path
from statistics import median
import overlap29 as base
from split29 import check, digest

PIN="56823471dae421e235adfb3adf9c84a48084d693e0c8bc8b8044ecea486ebc50"
STEPS=tuple(range(4,65,4))
LAYERS=tuple(range(3,64,4))

WORKER=r'''
class _Frame29:
    def __init__(self,t,index,rows):
        self.t,self.index,self.rows=t,index,rows
        self.n=sum(q for _,q in rows)
        self.thread=_thread29()
        self.layer=-1
        self.events={}
        self.main=t.npu.current_stream()

    def invoke(self,call,layers):
        from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl as Attention
        bound={id(l.self_attn.attn.impl):i for i,l in enumerate(layers) if i%4==3}
        _need29(sorted(bound.values())==list(range(3,64,4)),"ordinary layers")
        prior=Attention.forward
        @_wrap29(prior)
        def timed(impl,*args,**kw):
            if self.thread==_thread29() and id(impl) in bound:
                i=bound[id(impl)]
                _need29(i==self.layer+4 and self.t.npu.current_stream()==self.main and
                        not self.t.npu.is_current_stream_capturing(),"anchor order")
                self.layer=i
                self.events[i]=self.t.npu.Event(enable_timing=True)
                self.events[i].record()
            return prior(impl,*args,**kw)
        Attention.forward=timed
        try:
            result=call()
        finally:
            Attention.forward=prior
        _need29(self.layer==63 and len(self.events)==16,"missing anchor")
        self.events["done"]=self.events[63]
        return result

    def receipt(self):
        zero=self.events[3]
        times=[0.0]+[zero.elapsed_time(self.events[i]) for i in range(7,64,4)]
        return dict(index=self.index,n=self.n,layout=_layout29(self.rows),ms=times)


def _write29(t,frames):
    from tw_capture import physical,sha
    rank=t.distributed.get_rank()
    _need29(t.distributed.get_world_size()==4 and 0<=rank<4 and
            t.npu.current_device()==rank and physical(rank)==rank+2,"device")
    p=Path(os.environ["Q38_OBSERVE"]).parent/"q38_span32"
    p.mkdir(mode=0o700,exist_ok=True)
    _need29(not p.is_symlink() and not p.stat().st_mode&0o077,"permissions")
    d=dict(rank=rank,physical=rank+2,pid=os.getpid(),source=sha(__file__),
           frames=[f.receipt() for f in frames])
    with (p/f"rank-{rank}.json").open("x",encoding="utf-8") as file:
        print(json.dumps(d,allow_nan=False,sort_keys=True),file=file)
'''


def render(obs):
    check(digest(Path(base.__file__))==PIN,"pinned frame scheduler")
    site=base.render(obs)
    begin=site.index(b"class _Frame29:")
    end=site.index(b"def _register29(",begin)
    result=site[:begin]+WORKER.encode()+b"\n"+site[end:]
    for old,new in (('_STEPS29 = (8,24,40,56)','_STEPS29 = '+repr(STEPS)),
                    ('os.getenv("Q38_WEAVE_MODE")=="measure" and ',''),
                    ('_overlap29','_span32')):
        check(old.encode() in result,"anchor")
        result=result.replace(old.encode(),new.encode())
    compile(result,"<span32>","exec")
    return result


def summarize(series):
    check(len(series)==4,"expected four ranks")
    for x in series:
        check(len(x)==16 and x[0]==0 and all(math.isfinite(b) and b>a
              for a,b in zip(x,x[1:])),"timestamps")
    rank=max(range(4),key=lambda j:series[j][-1])
    winner=series[rank]
    return dict(critical=rank,wall_by_rank=[x[-1] for x in series],
                max_ms=winner[-1],median_cycle_ms=median(b-a for a,b in zip(winner,winner[1:])),
                timings=series)


def extract(ctx,owner,arm,rows):
    role="Aobs" if ctx.arm=="A" else "Bobs"
    root=Path(owner)/role
    source=ctx.rendered["tw_observe.py"]
    check(ctx.length==32768 and len(rows)==512 and all(r["position"]==i
          for i,r in enumerate(rows,1)),"trace scope")
    selected=[]
    for step,layout in enumerate(arm["layout"],1):
        coords=[[start,q] for _,start,q,_ in layout]
        if base._eligible29(coords):
            selected.append((step,coords,base._layout29(layout)))
    check(len(selected)>=max(STEPS),"too few eligible steps")
    path=root/"q38_span32"
    files=[path/f"rank-{i}.json" for i in range(4)]
    check(not path.is_symlink() and set(path.iterdir())==set(files),"inventory")
    pids=set()
    receipts=[]
    samples=[[] for _ in STEPS]
    for i,f in enumerate(files):
        trace=root/"q38_observe"/f"sample-{i}.jsonl"
        raw=trace.read_bytes()
        check(base._sha29(raw).hexdigest()==arm["summary"]["trace_sha256"][trace.name],"trace digest")
        head=json.loads(raw.splitlines()[0])
        check(f.is_file() and not f.is_symlink(),"worker record")
        doc=json.loads(f.read_bytes())
        check(doc["source"]==source==head["source"] and doc["pid"]==head["pid"] and
              doc["rank"]==i==head["rank"] and doc["physical"]==i+2==head["physical"]
              and len(doc["frames"])==len(STEPS),"worker identity")
        pids.add(doc["pid"])
        receipts.append(digest(f))
        for j,(index,frame) in enumerate(zip(STEPS,doc["frames"])):
            step,coords,_=selected[index-1]
            check(frame["index"]==index and frame["n"]==sum(q for _,q in coords) and
                  frame["layout"]==base._layout29(coords),"sample layout")
            samples[j].append(frame["ms"])
    check(len(pids)==4,"PIDs")
    out=[]
    for j,k in enumerate(STEPS):
        step,coords,layout=selected[k-1]
        out.append(dict(step=step,index=k,n=sum(q for _,q in coords),layout=layout,**summarize(samples[j])))
    return dict(samples=out,source=source,files=receipts,num_eligible=len(selected),
                layout=base._layout29(arm["layout"]),formal=False,
                anchors=list(LAYERS),device_only=True)


def compare(a,b):
    pin=digest(Path(__file__))
    for run,side in ((a,"A"),(b,"C")):
        check(run["arm"]==side and run["binding"]["extra"]==pin and
              run["formal"] is run["free"] is False and run["extra"]["prior_coverage"],"arms")
        check(all(run["compared"][x]["gates"]["full_layout"] and
                  run["compared"][x]["http"]["measured_exact"]==32 for x in ("R","R2")),"layout and IDs")
    x,y=[r["extra"]["probe"] for r in (a,b)]
    check(x["layout"]==y["layout"] and x["source"]==y["source"] and
          x["anchors"]==y["anchors"]==list(LAYERS) and
          len(x["samples"])==len(y["samples"])==len(STEPS),"paired anchors")
    times=[]
    for step,u,v in zip(STEPS,x["samples"],y["samples"]):
        check(all(u[k]==v[k] for k in ("layout","n","step","index")) and u["index"]==step,"different step")
        for t in (u,v):
            check(all(t[k]==w for k,w in summarize(t["timings"]).items()),"timing drift")
        times.append(dict(index=step,step=u["step"],n=u["n"],a=u["max_ms"],c=v["max_ms"],
                          saved_per_cycle_ms=(u["max_ms"]-v["max_ms"])/15))
    total=[sum(t[k] for t in times) for k in ("a","c")]
    return dict(owners=[a["owner"],b["owner"]],strict=[a["ordered_exact"],b["ordered_exact"]],
                formal=False,aggregate_device_ms=total,reduction=1-total[1]/total[0],
                wins=sum(t["a"]>t["c"] for t in times),steps=times)


if __name__=="__main__":
    if sys.argv[1:2]==["compare"]:
        check(len(sys.argv)==4,"two audits")
        print(json.dumps(compare(*(json.loads(Path(p).read_bytes()) for p in sys.argv[2:])),
                         sort_keys=True,allow_nan=False))
    else:
        import split29
        check(sys.argv[2:3] in (["A"],["C"]),"only native or combination")
        split29.main(sys.modules[__name__])

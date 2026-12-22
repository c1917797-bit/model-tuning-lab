"""Q64 live mixed-span diagnosis against the sealed, ordered native control.

Use only the original admission order. No reference choices or results are
passed to the server. C and Z share check frames, independent of timed steps.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS
import long28 as prior
import span32 as span
from long28 import old,p,check,digest,private,sha,base

HERE=Path(__file__).resolve().parent
PINS={"long28.py":"be06b057159df73f4ff559de03f610f59050524e3a752a1357c3c01ddfe8df03",
      "span32.py":"7f496af39c41b085245151db945e94fa4231622b388bb97672d9556858465330",
      "overlap29.py":span.PIN,**prior.PINS}
TARGETS=(8,40,72,104,136,168,200,232)


def eligible(rows):
    n=sum(q for _,q in rows)
    return (7168<=n<=8064 and n%2==0 and 0<sum(start<65536 for start,_ in rows)<len(rows)
            and max(q for _,q in rows)>256)


def schedule(layout):
    selected=[]
    for step,rows in enumerate(layout,1):
        coords=[[start,q] for _,start,q,_ in rows]
        if eligible(coords):
            selected.append((step,coords,span.base._layout29(rows)))
    return selected


def choose(heights):
    # First occurrence of each height is reserved for an untimed check.
    first={}
    for j,n in enumerate(heights,1):
        first.setdefault(n,j)
    timed={}
    for goal in TARGETS:
        options=[(abs(i-goal),i,n) for i,n in enumerate(heights,1)
                 if i>first[n]+1 and abs(i-goal)<16]
        check(options,"no repeated height in this stratum")
        _,i,n=min(options)
        timed[i]=n
    proof={first[n]:n for n in timed.values()}
    check(not set(proof)&set(timed) and len(timed)==8 and max(timed)+5<len(heights),
          "sampling plan")
    return dict(control=proof,timed=timed)


WORKER=r'''
class _Frame29(_Span36):
    def invoke(self,call,layers):
        import torch_npu as npu
        import tw_lean as flow
        from tw_capture import View
        before=flow.compute
        t=self.t
        self.checking=self.index in _proof36
        self.mode="check" if self.checking else _mode36
        wanted=(_proof36 if self.checking else _timed36)[self.index]
        _need29(self.n==wanted,"controlled height")
        self.edge=-1
        self.rows36=[]
        self.flags=[]
        self.start_bytes=t.npu.memory_allocated()
        self.peak=self.start_bytes
        @_wrap29(before)
        def run(lib,d,*args,**kw):
            if self.thread!=_thread29():
                return before(lib,d,*args,**kw)
            self.edge+=1
            i=self.edge
            if i<3 or i>62:
                return before(lib,d,*args,**kw)
            w=d["wup"]
            _need29(w.data_ptr()==layers[i].mlp.gate_up_proj.weight.data_ptr()
                    and tuple(w.shape)==(8704,5120) and len(d["x"])==self.n
                    and int(npu.get_npu_format(w))==2 and w.dtype==t.bfloat16
                    and t.npu.current_stream()==self.main,"original GateUp")
            packed=None
            pieces=[]
            op=lib.nn.functional.linear
            def linear(x,weight,*a,**k):
                nonlocal packed
                if weight is not w:
                    return op(x,weight,*a,**k)
                pieces.append(len(x))
                if self.mode=="C":
                    return op(x,weight,*a,**k)
                if packed is None:
                    packed=npu.npu_format_cast(w.detach(),29)
                    _need29(packed.data_ptr()!=w.data_ptr() and int(npu.get_npu_format(packed))==29
                            and packed.shape==w.shape and packed.dtype==w.dtype,"temporary NZ")
                y=op(x,packed,*a,**k)
                if self.checking:
                    ref=op(x,w,*a,**k)
                    _need29(y.shape==ref.shape==(len(x),8704) and y.dtype==ref.dtype==t.bfloat16,
                            "GateUp output scope")
                    self.flags.append(((y.view(t.int16)==ref.view(t.int16)) & t.isfinite(ref)).all())
                    return ref
                return y
            proxy=View(lib,nn=View(lib.nn,functional=View(lib.nn.functional,linear=linear)))
            out=before(proxy,d,*args,**kw)
            k=((self.n+576)//1152)*384
            _need29(pieces==[k,k,self.n-2*k] and (packed is None)==(self.mode=="C"),
                    "three GateUp calls")
            self.peak=max(self.peak,t.npu.memory_allocated())
            self.rows36.append(pieces)
            return out
        flow.compute=run
        try:
            out=super().invoke(call,layers)
        finally:
            flow.compute=before
        _need29(self.edge==62 and len(self.rows36)==60,"edge count")
        return out

    def receipt(self):
        row=super().receipt()
        flags=self.t.stack(self.flags).cpu().tolist() if self.flags else []
        row.update(variant=self.mode,edges=len(self.rows36),pieces=self.rows36,
                   checks=len(flags),failures=[i for i,f in enumerate(flags) if not f],
                   before_bytes=self.start_bytes,live_sample_bytes=self.peak)
        return row
'''


def render(source,mode,plan):
    check(mode in ("C","Z"),"mode")
    for f,h in PINS.items():
        check(sha((HERE/f).read_bytes().replace(b"\r\n",b"\n"))==h,"pin "+f)
    obs=p.render(source)
    raw=span.base.render(obs)[len(obs):]
    a,b=raw.index(b"class _Frame29:"),raw.index(b"def _register29(")
    left,right=span.WORKER.replace("class _Frame29:","class _Span36:").split("def _write29(")
    worker=left+WORKER+"\n\ndef _write29("+right
    suffix=raw[:a]+worker.encode()+raw[b:]
    points=tuple(sorted([*plan["timed"],*plan["control"]]))
    config=f"_STEPS29 = {points!r}\n_mode36={mode!r}\n_proof36={plan['control']!r}\n_timed36={plan['timed']!r}"
    for src,dst in (("_STEPS29 = (8,24,40,56)",config),("start<32768","start<65536"),
                    ('=="32768"','=="65536"'),("q38_span32","q38_span36"),("_overlap29","_span36")):
        check(src.encode() in suffix,"anchor "+src)
        suffix=suffix.replace(src.encode(),dst.encode())
    check(b"32768" not in suffix and b"_pack_assert28" not in obs,"original model")
    body=obs+suffix
    compile(body,"<tw_observe.span36>","exec")
    return body


expected=private(old.expected,__file__=__file__)
run=private(old.run,_run=private(old._run,_run=private(base.run,expected=expected)))


def setup(h,mode):
    f=h.parent/"natural-q64.QArrOr70/private/frozen.json"
    ctx,arm,receipts=old.setup(h,f,prior.PRIOR)
    heights=[sum(q for _,q in coords) for _,coords,_ in schedule(arm[0]["layout"])]
    plan=choose(heights)
    check(ctx.prior["historical"]["ready"] and ctx.rendered["tw_observe.py"]==p.OBSERVER
          and set(plan["timed"].values())<=set(ctx.prior["selected_rows"]),"prior ND coverage")
    before=ctx.mp.stage.__globals__["HERE"]
    body=render(p.blob(HERE/"tw_observe.py"),mode,plan)
    class Bundle:
        def __truediv__(self,key):
            if key=="tw_observe.py":
                return NS(read_bytes=lambda:body)
            return before/key
    ctx.mp=NS(stage=private(ctx.mp.stage,HERE=Bundle()))
    ctx.rendered["tw_observe.py"]=sha(body)
    ctx.binding.update(variant=mode,observer=sha(body),scope="15 cycles, GateUp only",
                       sample_heights={k:[list(r) for r in sorted(v.items())] for k,v in plan.items()},
                       format_policy="mixed only, transient NZ in Z",prior_scope="ND control only")
    return ctx,arm,receipts,plan


def extract(ctx,owner,arm,plan,mode):
    root=owner/"Bobs"
    source=ctx.rendered["tw_observe.py"]
    selected=schedule(arm["layout"])
    indices=sorted([*plan["timed"],*plan["control"]])
    check(ctx.length==65536 and len(selected)>=indices[-1],"layout")
    checks=0
    failures=[]
    live=[]
    path=root/"q38_span36"
    files=[path/f"rank-{i}.json" for i in range(4)]
    check(not path.is_symlink() and set(path.iterdir())==set(files),"inventory")
    pids=set()
    receipts=[]
    samples=[[] for _ in indices]
    for i,f in enumerate(files):
        trace=root/"q38_observe"/f"sample-{i}.jsonl"
        raw=trace.read_bytes()
        check(span.base._sha29(raw).hexdigest()==arm["summary"]["trace_sha256"][trace.name],"trace digest")
        head=json.loads(raw.splitlines()[0])
        check(f.is_file() and not f.is_symlink(),"worker record")
        doc=json.loads(f.read_bytes())
        check(doc["source"]==source==head["source"] and doc["pid"]==head["pid"] and
              doc["rank"]==i==head["rank"] and doc["physical"]==i+2==head["physical"]
              and len(doc["frames"])==len(indices),"worker identity")
        pids.add(doc["pid"])
        receipts.append(digest(f))
        for j,(index,frame) in enumerate(zip(indices,doc["frames"])):
            step,coords,_=selected[index-1]
            check(frame["index"]==index and frame["n"]==sum(q for _,q in coords) and
                  frame["layout"]==span.base._layout29(coords),"sample layout")
            n=frame["n"]
            k=((n+576)//1152)*384
            shadow=index in plan["control"]
            bucket="control" if shadow else "timed"
            check(n==plan[bucket][index] and frame["variant"]==("check" if shadow else mode)
                  and frame["edges"]==60 and frame["pieces"]==[[k,k,n-2*k]]*60
                  and frame["checks"]==(180 if shadow else 0)
                  and 0<frame["before_bytes"]<=frame["live_sample_bytes"],"frame scope")
            checks+=frame["checks"]
            if frame["failures"]:
                failures.append(dict(rank=i,index=index,parts=frame["failures"]))
            if not shadow:
                live.append(frame["live_sample_bytes"]-frame["before_bytes"])
            samples[j].append(frame["ms"])
    check(len(pids)==4,"PIDs")
    out=[]
    for j,k in enumerate(indices):
        step,coords,layout=selected[k-1]
        if k in plan["control"]:
            continue
        out.append(dict(step=step,index=k,n=sum(q for _,q in coords),layout=layout,**span.summarize(samples[j])))
    check(len(out)==8 and checks==len(plan["control"])*4*180 and len(live)==32,"count")
    return dict(samples=out,checks=checks,failures=failures,max_live_delta=max(live),source=source,files=receipts,num_eligible=len(selected),
                layout=span.base._layout29(arm["layout"]),formal=False,
                anchors=list(span.LAYERS),device_only=True)

def audit(ctx,owner,arm,receipts,plan,mode):
    check(owner.parent==ctx.scope and owner.name not in (old.old.RA,old.old.PB,ctx.prior["owner"]),
          "separate owner")
    observer=ctx.rendered["tw_observe.py"]
    current=NS(free=p.free,first_audit=private(p.first_audit,render=lambda s:render(s,mode,plan)),
               projection=private(p.projection,OBSERVER=observer))
    guarded=private(old.guarded,expected=expected,p=current)
    packed=guarded(ctx,owner,receipts)
    result=private(old.compare,guarded=lambda *a:packed)(ctx,owner,arm,receipts)
    sample=extract(ctx,owner,packed[0][0],plan,mode)
    result.update(owner=owner.name,mode=mode,span=sample,formal=False,formal_performance=False,
                  diagnostic_only=True,prior=ctx.prior,binding=ctx.binding,length=65536,
                  ordered_api_only=True,free_pair=False,free_admission=False,
                  numerical_gate_passed=False,same_input_ok=not sample["failures"])
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("--helpers",type=Path,required=True)
    cli.add_argument("mode",choices=("C","Z"))
    cli.add_argument("--owner",type=Path)
    opt=cli.parse_args()
    check(bool(opt.owner)==(opt.action=="audit"),"audit owner")
    ctx,arm,receipts,plan=setup(opt.helpers.resolve(strict=True),opt.mode)
    if opt.action=="run":
        run(ctx)
        return
    if opt.action=="plan":
        entry,_=expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        result=dict(role="Bobs",diagnostic_only=True,free_admission=False,
                    plugins=entry["plugin_hashes"],env=entry["plugin_env"],length=65536,
                    binding=ctx.binding,launcher=entry["launcher_sha"],formal=False)
    else:
        result=audit(ctx,opt.owner.resolve(strict=True),arm,receipts,plan,opt.mode)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if opt.owner and not (result["replay_exact"] and result["same_input_ok"]):
        raise SystemExit(2)


if __name__=="__main__":
    main()

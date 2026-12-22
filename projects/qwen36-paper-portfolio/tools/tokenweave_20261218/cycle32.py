"""Ordered Q32 logical C, four consecutive real mixed-step transitions.

python -B cycle32.py {plan,run,audit} C --helpers /.../pressure02 [--owner /...]
One observed model invocation per scheduled step. Endpoints are real device
events, never sums across ranks or a sum of the two concurrent stream clocks.
"""
from hashlib import sha256
import math
from pathlib import Path
import sys

import overlap29 as base

_PARENT = "56823471dae421e235adfb3adf9c84a48084d693e0c8bc8b8044ecea486ebc50"
_STEPS = (8,24,40,56)


def need(ok,msg):
    if not ok:
        raise RuntimeError("cycle32 "+msg)


def pin():
    raw = Path(base.__file__).read_bytes().replace(b"\r\n",b"\n")
    need(sha256(raw).hexdigest()==_PARENT and base._STEPS29==_STEPS,"observer drift")


def render(obs):
    """Reuse the pinned observer and only expand its observation window."""
    pin()
    src = base.render(obs)[len(obs):].decode()
    def change(a,b):
        nonlocal src
        need(src.count(a)==1,"source "+a)
        src = src.replace(a,b)
    change("Only time the projections at 2,3 and their consumers up to O at layer 4.",
           "O2 to O6, with a second boundary at attention 3 and 7 entry.")
    change("if i==4:", "if i==6:")
    change("if i not in (2,3):", "if i not in (2,3,4,5):")
    change("if self.layer!=i or self.thread!=_thread29():",'''if self.thread!=_thread29():
                return fn(*args,**kw)
            if name=="attention" and self.layer==6:
                self.mark("attention7.start")
                return fn(*args,**kw)
            many = isinstance(i,tuple)
            tag = str(self.layer)+"/"+name if many else name
            if self.layer not in (i if many else (i,)):''')
    for end in ("start","end"):
        change('self.mark(name+".'+end+'")','self.mark(tag+".'+end+'")')
    for tag in ("gdn","fla","vtc","ba"):
        change('"'+tag+'",3)','"'+tag+'",(3,4,5))')
    change("if self.layer==3 and block.phase", "if self.layer in (3,4,5) and block.phase")
    # O6 begins before layer 7 Attention.forward. Wait for the last event to
    # retire on a later naturally scheduled step, with no synchronous probe.
    change('f.events["done"].query()', 'f.events["attention7.start"].query()')
    body = obs+src.encode()
    compile(body,"<tw_observe.cycle32>","exec")
    return body


def summarize(e):
    need(isinstance(e,dict) and all(type(v) in (float,int) and math.isfinite(v)
         and v>=0 for v in e.values()) and e.get("2/begin")==0,"invalid time")
    def ordered(*keys):
        for k in keys:
            need(k in e,"missing "+k)
        for a,b in zip(keys,keys[1:]):
            need(e[a]<=e[b]+.002,"order "+a+" to "+b)
    def span(k):
        return k+".start",k+".end"
    def duration(k,required=True):
        a,b = span(k)
        ordered(a,b)
        ms = max(0.,e[b]-e[a])
        need(not required or ms>0,"empty "+k)
        return ms
    def intersection(a,b):
        return max(0.,min(e[a+".end"],e[b+".end"])-max(e[a+".start"],e[b+".start"]))
    ordered("2/begin","attention.start","done","attention7.start")
    out = dict(whole=e["done"],attention_cycle=e["attention7.start"]-e["attention.start"],
               attention_head=e["attention.start"],attention_tail=e["attention7.start"]-e["done"])
    need(min(out.values())>0,"empty cycle boundary")
    for i in range(2,6):
        p = f"{i}/"
        close = f"{i+1}/begin" if i<5 else "done"
        # Main stream and reduction stream are distinct. Only check causal
        # producer / wait / consumer dependencies across streams.
        compute = [p+x+"."+str(j) for x in ("o","mlp","q") for j in range(3)]
        reduce = [p+x+"."+str(j) for x in ("ar1","ar2") for j in range(3)]
        waits = [p+"wait."+str(j) for j in range(6)]
        merges = [p+"merge_norm",p+"merge_q"]
        main = compute[:3]+[k for pair in zip(waits,compute[3:]) for k in pair]+merges
        ordered(p+"begin",*(key for k in main for key in span(k)),p+"end",close)
        ordered(*(key for k in reduce for key in span(k)))
        ordered(p+"mlp.0.start",*span(p+"gate"),p+"mlp.0.end")
        for j,k in enumerate(reduce):
            ordered(compute[j]+".end",*span(k),waits[j]+".end",compute[j+3]+".start")
        out[p+"edge"] = e[close]-e[p+"begin"]
        out[p+"projection"] = e[p+"end"]-e[p+"begin"]
        out[p+"consumer_interval"] = e[close]-e[p+"end"]
        for j,name in enumerate(("o","mlp","q")):
            out[p+name] = sum(duration(k) for k in compute[j*3:j*3+3])
        for name in ("gate","merge_norm","merge_q"):
            out[p+name] = duration(p+name,name=="gate")
        out[p+"wait_sum"] = sum(duration(k,False) for k in waits)
        out[p+"last_wait"] = duration(waits[-1],False)
        out[p+"ar_norm_sum"] = sum(duration(k) for k in reduce)
        out[p+"compute_ar_norm_intersection"] = sum(intersection(k,c) for k in reduce for c in compute)
        out[p+"gate_ar_norm_intersection"] = sum(intersection(k,p+"gate") for k in reduce)
        # Main-stream residual includes input gathers and unlabelled gaps.
        out[p+"projection_other"] = out[p+"projection"]-sum(duration(k,False) for k in main)
        if i==2:
            ordered(p+"end","attention.start",*span("fia"),"attention.end",close)
            out["attention"] = duration("attention")
            out["fia"] = duration("fia")
            known = out["attention"]
        else:
            ordered(p+"end",*span(p+"ba"),p+"gdn.start",*span(p+"fla"),
                    *span(p+"vtc"),p+"gdn.end",close)
            for tag in ("ba","gdn","fla","vtc"):
                out[p+tag] = duration(p+tag)
            known = out[p+"ba"]+out[p+"gdn"]
        out[p+"consumer_other"] = out[p+"consumer_interval"]-known
    for tag in ("ba","gdn","fla","vtc"):
        out[tag] = sum(out[f"{i}/{tag}"] for i in (3,4,5))
    for tag in ("projection","o","mlp","q","merge_norm","merge_q","wait_sum",
                "ar_norm_sum","compute_ar_norm_intersection","gate_ar_norm_intersection",
                "projection_other","consumer_interval","consumer_other"):
        out[tag] = sum(out[f"{i}/{tag}"] for i in range(2,6))
    need(math.isclose(out["projection"]+out["consumer_interval"],out["whole"],abs_tol=1e-6),
         "incomplete partition")
    return out


def extract(ctx,owner,arm,rows):
    from split29 import private
    pin()
    # Inherit all 29 inventory, PID, sampler, source, layout and rank pins.
    # The pinned extractor walks rank-major and then eligible-step order.
    seen = []
    def collect(e):
        spans = summarize(e)
        seen.append(spans)
        return spans
    report = private(base.extract,summarize=collect)(ctx,owner,arm,rows)
    need(len(seen)==4*len(_STEPS) and len(report["samples"])==len(_STEPS),"coverage")
    for j,sample in enumerate(report["samples"]):
        records = seen[j::len(_STEPS)]
        slow = sample["slow_rank"]
        need(sample["eligible"]==_STEPS[j] and records[slow]==sample["slow_rank_ms"]
             and all(v==4 for v in sample["observed"].values()),"rank coverage")
        intervals = [r["attention_cycle"] for r in records]
        a = max(range(4),key=intervals.__getitem__)
        sample.update(slow_physical=slow+2,rank_whole_ms=[r["whole"] for r in records],
                      rank_attention_cycle_ms=intervals,attention_slow_rank=a,
                      attention_slow_ms=intervals[a])
    report.update(boundary="O2 begin to O6 begin",
                  attention_boundary="AscendAttentionBackendImpl.forward entry layers 3 to 7",
                  transitions=[[i,i+1] for i in range(2,6)],
                  partition=["o","mlp","q","merge_norm","merge_q","wait_sum",
                             "projection_other","attention","ba","gdn","consumer_other"],
                  note="Use slow_rank_ms on one O cycle. AR+norm, gate, FIA, FLA, VTC and "
                       "attention_cycle are overlapping or alternate views. Do not add them.")
    return report


if __name__=="__main__":
    import split29
    need(len(sys.argv)>=3 and sys.argv[2]=="C","C only")
    split29.main(sys.modules[__name__])

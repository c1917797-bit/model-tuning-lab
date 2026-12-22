"""Sparse Q32 C or C+NZ mixed-step observation; run via split29, diagnostic only."""
import json
import math
from pathlib import Path
from statistics import median
import sys

# BEGIN WORKER29
from contextlib import ExitStack as _Exit29
from functools import wraps as _wrap29
from hashlib import sha256 as _sha29
from threading import get_ident as _thread29
import json
import os
from pathlib import Path

_STEPS29 = (8,24,40,56)
_CORE29 = "edaae217daf4f2200a3e02653603c16b3034d642415daeab34ab099aa2df2e2a"


def _need29(ok,msg):
    if not ok:
        raise RuntimeError("overlap29 "+msg)


def _layout29(rows):
    return _sha29(json.dumps(rows,separators=(",",":")).encode()).hexdigest()


def _eligible29(rows):
    n = sum(q for _,q in rows)
    return (7168<=n<=8064 and n%2==0 and 0<sum(start<32768 for start,_ in rows)<len(rows)
            and max(q for _,q in rows)>256)


class _Frame29:
    """Only time the projections at 2,3 and their consumers up to O at layer 4."""
    def __init__(self,t,index,rows):
        self.t,self.index,self.rows = t,index,rows
        self.n = sum(q for _,q in rows)
        self.thread = _thread29()
        self.layer = -1
        self.events = {}
        self.main = t.npu.current_stream()

    def mark(self,key):
        _need29(key not in self.events and self.t.npu.current_stream()==self.main,"marker "+key)
        e = self.t.npu.Event(enable_timing=True)
        e.record()
        self.events[key] = e

    def timed(self,fn,name,i):
        @_wrap29(fn)
        def timed(*args,**kw):
            if self.layer!=i or self.thread!=_thread29():
                return fn(*args,**kw)
            self.mark(name+".start")
            out = fn(*args,**kw)
            self.mark(name+".end")
            return out
        return timed

    def project(self,fn,layers):
        from tw_capture import View
        @_wrap29(fn)
        def compute(t,d,*args,**kw):
            if self.thread!=_thread29():
                return fn(t,d,*args,**kw)
            self.layer+=1
            i = self.layer
            if i==4:
                self.mark("done")
            if i not in (2,3):
                return fn(t,d,*args,**kw)
            _need29(len(d["x"])==self.n and
                    d["wup"].data_ptr()==layers[i].mlp.gate_up_proj.weight.data_ptr()
                    and d["wq"].shape[0]==(3584 if i==2 else 4096),"layer routing")
            prefix = str(i)+"/"
            self.mark(prefix+"begin")
            waits = []
            def wait(e):
                tag = prefix+"wait."+str(len(waits))
                waits.append(e)
                self.mark(tag+".start")
                self.main.wait_event(e)
                self.mark(tag+".end")
            proxy = View(self.main,wait_event=wait)
            def current():
                active = t.npu.current_stream()
                return proxy if active==self.main else active
            def cat(xs,*a,**k):
                if len(xs)!=36:
                    return t.cat(xs,*a,**k)
                label = "merge_norm" if xs[0].shape[-1]==d["wup"].shape[1] else "merge_q"
                return self.timed(t.cat,prefix+label,i)(xs,*a,**k)
            count = 0
            def linear(x,w,*a,**k):
                nonlocal count
                op = t.nn.functional.linear
                if w is d["wup"]:
                    if not count:
                        op = self.timed(op,prefix+"gate",i)
                    count+=1
                return op(x,w,*a,**k)
            observed = View(t,npu=View(t.npu,current_stream=current),cat=cat,
                            nn=View(t.nn,functional=View(t.nn.functional,linear=linear)))
            profile = {}
            out = fn(observed,d,*args,profile=profile,**kw)
            self.mark(prefix+"end")
            _need29(count==3 and len(waits)==len({id(x) for x in waits})==6,"consumer topology")
            self.events.update({prefix+k:v for k,v in profile.items()})
            return out
        return compute

    def invoke(self,call,layers):
        import tw_lean as flow
        import tw_live as live
        import vtc22
        from tw_capture import View
        from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl as Attention
        from vllm_ascend.ops import gdn
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention as GDN
        _need29(live.flow is flow and len(layers)==64 and
                gdn.AscendGatedDeltaNetAttention._forward_core is GDN._forward_core,"stack")
        with _Exit29() as exits:
            def patch(obj,key,value):
                if key in vars(obj):
                    exits.callback(setattr,obj,key,vars(obj)[key])
                else:
                    exits.callback(delattr,obj,key)
                setattr(obj,key,value)
            def wrap(obj,key,label,layer):
                fn = self.timed(getattr(obj,key),label,layer)
                patch(obj,key,staticmethod(fn) if isinstance(vars(obj).get(key),staticmethod) else fn)
            patch(flow,"compute",self.project(flow.compute,layers))
            wrap(Attention,"forward","attention",2)
            wrap(Attention,"forward_fused_infer_attention","fia",2)
            core = self.timed(GDN._forward_core,"gdn",3)
            patch(GDN,"_forward_core",core)
            patch(gdn.AscendGatedDeltaNetAttention,"_forward_core",core)
            device = gdn.DeviceOperator
            patch(gdn,"DeviceOperator",View(device,fla_gdn_prefill=self.timed(
                device.fla_gdn_prefill,"fla",3)))
            wrap(vtc22.Merge,"place","vtc",3)
            old = live.Block.gemm
            ba = self.timed(old,"ba",3)
            @_wrap29(old)
            def gemm(block,op,*a,**kw):
                if self.layer==3 and block.phase is None and len(a)>1 and tuple(a[1].shape)==(24,5120):
                    return ba(block,op,*a,**kw)
                return old(block,op,*a,**kw)
            patch(live.Block,"gemm",gemm)
            out = call()
        _need29(self.layer==62,"incomplete model")
        return out

    def receipt(self):
        zero = self.events["2/begin"]
        return dict(index=self.index,n=self.n,layout=_layout29(self.rows),projections=self.layer+1,
                    ms={k:(0.0 if v is zero else zero.elapsed_time(v)) for k,v in self.events.items()})


def _write29(t,frames):
    from tw_capture import physical,sha
    rank = t.distributed.get_rank()
    _need29(t.distributed.get_world_size()==4 and 0<=rank<4 and
            t.npu.current_device()==rank and physical(rank)==rank+2,"device")
    path = Path(os.environ["Q38_OBSERVE"]).parent/"q38_overlap29"
    path.mkdir(mode=0o700,exist_ok=True)
    _need29(not path.is_symlink() and not path.stat().st_mode&0o077,"permissions")
    import tw_lean
    import vtc22
    record = dict(rank=rank,physical=rank+2,pid=os.getpid(),source=sha(__file__),
                  core=sha(tw_lean.__file__),vtc=sha(vtc22.__file__),
                  frames=[f.receipt() for f in frames])
    with (path/f"rank-{rank}.json").open("x",encoding="utf-8") as file:
        print(json.dumps(record,allow_nan=False,sort_keys=True),file=file)


def _register29(previous):
    previous()
    if not os.getenv("Q38_OBSERVE"):
        return
    import torch
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old = NPUModelRunner._model_forward
    if getattr(old,"_overlap29",False):
        return
    _need29(os.getenv("Q38_WEAVE_MODE")=="measure" and os.getenv("Q38_OBSERVE_LENGTH")=="32768"
            and os.getenv("HCCL_DETERMINISTIC")=="true","wrong service")
    frames = []
    count = delay = 0

    @_wrap29(old)
    def forward(worker,*args,**kw):
        nonlocal count,delay
        def call():
            return old(worker,*args,**kw)
        if count>_STEPS29[-1] or torch.npu.is_current_stream_capturing():
            return call()
        if count==_STEPS29[-1]:
            delay+=1
            # One batched host read of completed event timestamps, never tensors.
            # A later scheduled forward naturally retires both streams.
            if delay%5==0 and all(f.events["done"].query() for f in frames):
                _write29(torch,frames)
                frames.clear()
                count+=1
            return call()
        b = worker.input_batch
        if len(b.req_ids)<2:
            return call()
        q = worker.query_start_loc.np
        rows = [[int(b.num_computed_tokens_cpu[j]),int(q[j+1])-int(q[j])] for j in range(len(b.req_ids))]
        if not _eligible29(rows):
            return call()
        count+=1
        if count not in _STEPS29:
            return call()
        layers = getattr(worker.model,"language_model",worker.model).model.layers
        frame = _Frame29(torch,count,rows)
        output = frame.invoke(call,layers)
        frames.append(frame)
        return output

    forward._overlap29 = True
    NPUModelRunner._model_forward = forward
# END WORKER29


def render(obs):
    _need29(isinstance(obs,bytes) and b"_register29" not in obs and b"def register():" in obs,
            "source")
    source = Path(__file__).read_bytes().replace(b"\r\n",b"\n").split(b"# BEGIN WORKER29\n",1)[1].split(b"# END WORKER29",1)[0]
    body = obs+b"\n"+source+b"\n_before29=register\ndef register():\n    _register29(_before29)\n"
    compile(body,"<tw_observe.overlap29>","exec")
    return body


def summarize(events):
    # Times are device offsets relative to the same worker's O(2) boundary.
    # No rank-to-rank absolute clock subtraction.
    e = events
    _need29(all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in e.values())
            and e["2/begin"]==0 and e["done"]>0,"invalid time")
    def ordered(*keys):
        _need29(all(e[a]<=e[b]+.002 for a,b in zip(keys,keys[1:])),"event order")
    def duration(tag):
        ordered(tag+".start",tag+".end")
        return max(0,e[tag+".end"]-e[tag+".start"])
    def span(tag):
        return [tag+".start",tag+".end"]
    out = {"whole":e["done"]}
    for i,close in ((2,"3/begin"),(3,"done")):
        p = str(i)+"/"
        ordered(p+"begin",p+"o.0.start",p+"o.2.end",p+"wait.0.start",
                p+"mlp.0.start",*span(p+"gate"),p+"mlp.0.end",p+"mlp.2.end",
                p+"q.0.start",p+"q.2.end",*span(p+"merge_norm"),*span(p+"merge_q"),p+"end",close)
        out[p+"projection"] = e[p+"end"]-e[p+"begin"]
        out[p+"consumer_interval"] = e[close]-e[p+"end"]
        out[p+"edge"] = e[close]-e[p+"begin"]
        out[p+"wait_sum"] = sum(duration(p+"wait."+str(j)) for j in range(6))
        out[p+"last_wait"] = duration(p+"wait.5")
        for tag in ("gate","merge_norm","merge_q"):
            out[p+tag] = duration(p+tag)
        keys = [p+x+"."+str(j) for x in ("ar1","ar2") for j in range(3)]
        ordered(*(z for k in keys for z in span(k)))
        for j,k in enumerate(keys):
            consumer = p+("mlp." if j<3 else "q.")+str(j%3)
            producer = p+("o." if j<3 else "mlp.")+str(j%3)
            ordered(*span(producer),*span(k),p+"wait."+str(j)+".end",*span(consumer))
        out[p+"ar_norm_sum"] = sum(duration(k) for k in keys)
        out[p+"gate_ar_norm_intersection"] = sum(max(0,min(e[k+".end"],e[p+"gate.end"])
            -max(e[k+".start"],e[p+"gate.start"])) for k in keys)
    for tag in ("attention","fia","ba","gdn","fla","vtc"):
        _need29((tag+".start" in e)==(tag+".end" in e),"partial interval")
        if tag+".start" in e:
            out[tag] = duration(tag)
    ordered("2/end","attention.start",*span("fia"),"attention.end","3/begin")
    ordered("3/end","gdn.start",*span("fla"),"gdn.end","done")
    if "ba" in out:
        ordered("3/end",*span("ba"),"gdn.start")
    if "vtc" in out:
        ordered("fla.end",*span("vtc"),"gdn.end")
    return out


def extract(ctx,owner,arm,rows):
    root = Path(owner)/"Bobs"
    source = ctx.rendered["tw_observe.py"]
    _need29(ctx.length==32768 and ctx.rendered["tw_lean.py"]==_CORE29 and
            len(rows)==512 and all(r["position"]==i for i,r in enumerate(rows,1)),
            "trace scope")
    selected = []
    for step,layout in enumerate(arm["layout"],1):
        coordinates = [[s,q] for _,s,q,_ in layout]
        if _eligible29(coordinates):
            selected.append((step,coordinates))
    _need29(len(selected)==arm["summary"]["eligible_steps"]>=max(_STEPS29),"eligible steps")
    directory = root/"q38_overlap29"
    files = [directory/f"rank-{i}.json" for i in range(4)]
    _need29(not directory.is_symlink() and set(directory.iterdir())==set(files),"inventory")
    by_step = [[] for _ in _STEPS29]
    hashes,pids = [],set()
    for rank,file in enumerate(files):
        _need29(file.is_file() and not file.is_symlink(),"worker path")
        samp = root/"q38_observe"/f"sample-{rank}.jsonl"
        raw = samp.read_bytes()
        _need29(_sha29(raw).hexdigest()==arm["summary"]["trace_sha256"][samp.name],"sampler pin")
        head = json.loads(raw.splitlines()[0])
        raw = file.read_bytes()
        hashes.append(_sha29(raw).hexdigest())
        rec = json.loads(raw)
        _need29(rec["source"]==source==head["source"] and rec["pid"]==head["pid"] and
                rec["rank"]==rank==head["rank"] and rec["physical"]==rank+2==head["physical"]
                and rec["core"]==_CORE29 and rec["vtc"]==ctx.rendered["vtc22.py"]
                and len(rec["frames"])==len(_STEPS29),"worker identity")
        pids.add(rec["pid"])
        for j,(index,frame) in enumerate(zip(_STEPS29,rec["frames"])):
            step,coords = selected[index-1]
            _need29(frame["index"]==index and frame["n"]==sum(q for _,q in coords)
                    and frame["projections"]==63 and frame["layout"]==_layout29(coords),"sample layout")
            by_step[j].append(summarize(frame["ms"]))
    _need29(len(pids)==4,"duplicate worker")
    summary = []
    for index,records in zip(_STEPS29,by_step):
        step,coords = selected[index-1]
        slow = max(range(4),key=lambda r:records[r]["whole"])
        shared = set.intersection(*(set(r) for r in records))
        summary.append(dict(eligible=index,step=step,n=sum(q for _,q in coords),slow_rank=slow,
                            slow_rank_ms=records[slow],
                            rank_median_ms={k:median(r[k] for r in records) for k in shared},
                            observed={k:sum(k in r for r in records) for k in ("vtc","ba","fia","fla")}))
    return dict(boundary="projection 2 begin to projection 4 begin",samples=summary,
                rank_sha256=hashes,diagnostic_only=True,formal=False,model_claim=False,
                timing_gain_claim=False)


if __name__=="__main__":
    import split29
    _need29(len(sys.argv)>=3 and sys.argv[2] in ("C","Z"),"C or Z only")
    split29.main(sys.modules[__name__])

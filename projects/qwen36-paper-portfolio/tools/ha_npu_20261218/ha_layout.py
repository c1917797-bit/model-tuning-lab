"""HA-NPU section 6 at the exposed GDN boundary. Collect costs, serve native only."""
from functools import wraps
import json
import os
from pathlib import Path

from gdn_prefill_probe import bypass_reason, exact, need, digest, PINS

PATHS = ("THK", "TTK", "HHK", "HTK", "THV", "TTV", "HHV", "HTV")


def measure(t, norm, order, args):
    q,k,v,g,beta,state,scale,meta,kernel = args
    first,second,orientation = order
    def mark():
        e=t.npu.Event(enable_timing=True)
        e.record()
        return e
    def layout(x,change):
        return (x.transpose(1,2) if change else x).contiguous()
    a=mark()
    q1=norm(layout(q,first=="H")).contiguous()
    k1=norm(layout(k,first=="H")).contiguous()
    v1=layout(v,first=="H")
    b=mark()
    q2,k2,v2=(layout(x,first!=second) for x in (q1,k1,v1))
    # Keep the live canonical V,K state unaliased across all trials.
    h=state.clone(memory_format=t.contiguous_format) if orientation=="V" else state.transpose(-1,-2).contiguous()
    gg=g.to(t.float32).contiguous()
    bb=beta.to(v.dtype).contiguous()
    c=mark()
    output,final,*_=kernel(q2,k2,v2,gg,bb,initial_state=h,output_final_state=True,chunk_size=64,
                            cu_seqlens=meta.cu_seqlens_host,chunk_indices=meta.chunk_indices_chunk64_host,
                            scale=scale,layout="BNSD" if second=="H" else "BSND",use_exp2=False,
                            use_qk_l2norm_in_kernel=False,allow_neg_eigval=False,disable_recompute=True,
                            state_v_first=orientation=="V")
    d=mark()
    restored=final.contiguous() if orientation=="V" else final.transpose(-1,-2).contiguous()
    z=mark()
    return (output,restored),(a,b,c,d,z)


def attach(worker,root):
    import torch
    import inspect
    from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
    from vllm_ascend.device import device_op
    from vllm_ascend.ops import gdn
    from importlib.metadata import version
    need(all(version(n).split("+")[0]=="0.30.0" for n in ("vllm","vllm-ascend")),"stack")
    need(digest(Path(__file__).with_name("gdn_prefill_probe.py"))==
         "d3b521ed8df2bb70a947c8d8504e7b29715006823563434037972e34e485336f","probe hash")
    need(digest(device_op.__file__)==PINS["device_op"] and digest(gdn.__file__)==PINS["gdn"]
         and digest(inspect.getsourcefile(l2norm_fwd)) in PINS["norm"],"native drift")
    need(torch.distributed.get_world_size()==4,"expected TP4")
    rank=torch.distributed.get_rank()
    owner=gdn.DeviceOperator
    need(owner is device_op.BaseDeviceAdaptor,"dispatch")
    original=owner.fla_gdn_prefill
    need(original.__globals__ is vars(device_op),"conflicting adapter")
    stream=(root/f"rank-{rank}.jsonl").open("x",buffering=1)
    def emit(**kw):
        print(json.dumps(dict(rank=rank,**kw),allow_nan=False),file=stream)
    emit(event="init",pid=os.getpid(),plugin=digest(__file__),paths=PATHS)
    runner=worker.model_runner
    run=runner.execute_model
    step=0
    active=False
    calls=0
    rejected={}

    @wraps(original)
    def adapter(q,k,v,g,beta,initial_state,scale,prebuilt_meta,fused_fwd):
        nonlocal calls
        args=q,k,v,g,beta,initial_state,scale,prebuilt_meta,fused_fwd
        result=original(*args)
        if not active:
            return result
        calls+=1
        if calls!=1+(step-1)%48:
            return result
        need(not bypass_reason(torch,*args[:6],prebuilt_meta),"unexpected mixed FLA geometry")
        tests={}
        # Rotate and reverse in blocks. Never commit a trial state.
        off=(step-1)%8
        paths=list(PATHS[off:]+PATHS[:off])
        if ((step-1)//8)%2:
            paths.reverse()
        for code in paths:
            if code in rejected:
                tests[code]=dict(rejected_at=rejected[code],workspace_error=161002)
                continue
            try:
                values,events=measure(torch,l2norm_fwd,code,args)
            except RuntimeError as err:
                # A pre-launch API rejection disqualifies this path for the run.
                # Never catch an execution error, or lose either control.
                if (str(err).strip()!="fla_npu(stable): aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize failed: 161002"
                        or code in ("THK","HHK")):
                    raise
                rejected[code]=step
                tests[code]=dict(rejected_at=step,workspace_error=161002)
                continue
            ok=exact(torch,result,values)
            events[-1].synchronize()
            ms=[x.elapsed_time(y) for x,y in zip(events,events[1:])]
            tests[code]=dict(ok=ok,ms=ms,total=events[0].elapsed_time(events[-1]))
        emit(event="cost",step=step,call=calls,tokens=q.shape[1],sequences=len(prebuilt_meta.cu_seqlens_host)-1,
             tests=tests)
        return result

    @wraps(run)
    def execute(scheduler_output,*args,**kw):
        nonlocal active,step,calls
        counts=scheduler_output.num_scheduled_tokens
        if not scheduler_output.scheduled_spec_decode_tokens or not any(n>2 for n in counts.values()):
            return run(scheduler_output,*args,**kw)
        need(not active,"overlap")
        step+=1
        calls=0
        active=True
        try:
            result=run(scheduler_output,*args,**kw)
            need(calls==48,"FLA coverage")
            emit(event="closed",step=step,calls=calls,requests=len(counts),scheduled=sum(counts.values()))
            return result
        finally:
            active=False
    owner.fla_gdn_prefill=staticmethod(adapter)
    runner.execute_model=execute


def register():
    if not os.environ.get("Q38_HA_LAYOUT"):
        return
    from vllm_ascend.worker.worker import NPUWorker
    old=NPUWorker.load_model
    if getattr(old,"_layout_costs",False):
        return
    @wraps(old)
    def load(worker,*args,**kw):
        result=old(worker,*args,**kw)
        attach(worker,Path(os.environ["Q38_HA_LAYOUT"]))
        return result
    load._layout_costs=True
    NPUWorker.load_model=load

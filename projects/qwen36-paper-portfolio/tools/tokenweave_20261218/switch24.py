"""Intervene on BA only. Same Q/K/V and prior state, isolated native FLA.

Rebuild both histories from prompt tokens; hold QKV and convolution fixed at A.
Compare to the real A/R trajectories before attributing any difference.
"""
from collections import Counter
import json
from pathlib import Path
import cause24 as base
import conv24
import stable24
from state24 import digest,check,private

HERE=Path(__file__).resolve().parent
SOURCES=("switch24.py","switch24_owner.sh","stable24.py")


def plan(h,f):
    cfg=base.plan(h,f)
    cfg.pop("pin")
    cfg["sources"].update({k:digest(HERE/k) for k in SOURCES})
    cfg["arms"]=["A_initial_A_gate","A_initial_R_gate","R_initial_R_gate"]
    cfg["fixed"]="A convolution and single-segment native FLA"
    return dict(cfg,pin=base.identity(cfg))


def replay(t,m,weights,row,prompt,previous):
    from vllm_ascend.ops.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
    gdn=conv24._native()
    start,n=row["start"],row["q"]
    check((start==0)==(previous is None),"uninitialized state")
    conv_prev=previous[0] if previous else None
    d,_=base.probe(t,m,weights,row,prompt,conv_prev)
    cut=prompt[start:start+n]
    x=m.project(cut,offset=row["loc"][0][0],total=row["loc"][0][1])
    norm=x["norm_in"].contiguous()
    d["stable"]=stable24.evaluate(t,m,row,norm)
    qkv=x["qkv"].contiguous()
    conv=conv24.replay(qkv,x["b"].contiguous(),x["a"].contiguous(),conv_prev,weights)
    other,total=row["loc"][1]
    y=norm.new_zeros((total,5120))
    y[other:other+n].copy_(norm)
    ba=m.gemm(y,m.weights["ba"],None)[other:other+n]
    check(base.snap(t,ba)==d["ba"]["R"],"BA replay changed")
    g,beta=gdn.DeviceOperator.fused_gdn_gating(weights.A_log,ba[:,12:].contiguous(),
                                               ba[:,:12].contiguous(),weights.dt_bias)
    meta=_build_non_spec_chunked_prefill_metadata(
        None,t.tensor([0,n],device="cpu",dtype=t.int64),qkv.device,build_device_metadata=False)
    initial=(previous[1:] if previous else (t.zeros((1,12,128,128),device=qkv.device,
                                                     dtype=t.float32),)*2)
    d["switch"]={}
    def invoke(arm,s0,gate,rate):
        before=base.snap(t,s0[0])
        kernel=gdn._get_fla_gdn_prefill_op()
        check(kernel is not None,"missing native FLA")
        out,last=gdn.DeviceOperator.fla_gdn_prefill(
            q=conv["q"],k=conv["k"],v=conv["v"],g=gate,beta=rate,
            initial_state=s0.clone(),scale=128**-0.5,prebuilt_meta=meta,fused_fwd=kernel)
        d["switch"][arm]=dict(g=base.snap(t,gate[0]),beta=base.snap(t,rate[0]),
                               initial=before,fla_out=base.snap(t,out[0]),final=base.snap(t,last[0]))
        return last
    sa=invoke("AA",initial[0],conv["g"],conv["beta"])
    invoke("AR",initial[0],g,beta)
    sr=invoke("RR",initial[1],g,beta)
    return d,(conv["conv_out_state"],sa,sr)


def explain(record,traces):
    info=base.observe(record,traces)
    key=(info["key"],info["start"])
    x,y=[t[key]["data"] for t in traces]
    values=record["switch"]
    aa,ar,rr=[values[k] for k in ("AA","AR","RR")]
    check(aa["initial"]==ar["initial"] and
          all(ar[k]==rr[k] for k in ("g","beta")),"intervention not isolated")
    def matches(replay,trace):
        return all(replay[k]==trace[k]["sha"] for k in replay)
    def change(a,b,fields):
        return [k for k in fields if a[k]!=b[k]]
    equal_qkv=all(x[k]==y[k] and x[k]["sha"]==record["project"]["A"][k] for k in ("q","k","v"))
    qualified=info["matched"] and equal_qkv and matches(aa,x) and matches(rr,y)
    result=change(aa,ar,("g","beta","fla_out","final"))
    same_initial=aa["initial"]==rr["initial"]
    same_inputs=same_initial and all(aa[k]==rr[k] for k in ("g","beta"))
    note=record["stable"]
    check(note["native"]=={k:record["ba"][k] for k in ("A","R","solo")},"BA reference drift")
    methods={}
    for k,item in note["methods"].items():
        hashes=item["sha256"]
        eq={arm:hashes[arm]==note["native"][arm] for arm in ("A","R","solo")}
        methods[k]=dict(invariant=len(set(hashes.values()))==1,both=eq["A"] and eq["R"],**eq)
    return dict(info,qualified=qualified,equal_qkv=equal_qkv,same_initial=same_initial,
                same_inputs=same_inputs,gate_only_changes=result,stability=methods,
                matches_A=matches(aa,x),matches_R=matches(rr,y),
                sufficient=qualified and same_initial and aa!=rr and ar==rr and
                bool({"fla_out","final"}.intersection(result)))


def audit(plan_path,pin,out,paths):
    doc=private(base.audit,observe=explain)(plan_path,pin,out,paths)
    counts=Counter()
    first={}
    for x in doc["rows"]:
        for name in ("qualified","same_initial","equal_qkv","matches_A","matches_R","sufficient"):
            counts[name]+=int(x[name])
        if x["matched"]:
            for name,data in x["stability"].items():
                for label,flag in data.items():
                    counts[name+"_"+label]+=int(flag)
        if x["sufficient"]:
            first.setdefault(x["key"],{}).setdefault(x["rank"],x["start"])
    doc.update(projection_only=False,layer_zero_only=True,controlled_FLA=True,
               first_sufficient=first,intervention=counts,
               interpretation="First sufficient BA-only effect conditional on identical initial and exact service matches. No output-token causation.")
    return doc


if __name__=="__main__":
    p=base.argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","run","check","audit"))
    for name in ("plan","helpers","frozen","out","report","replay-report"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True))
    p.add_argument("--pin")
    o=p.parse_args()
    if o.action=="plan":
        print(json.dumps(plan(o.helpers,o.frozen),sort_keys=True,allow_nan=False))
    elif o.action=="check":
        base.load_plan(o.plan,o.pin)
    elif o.action=="run":
        private(base.run,probe=replay)(o.plan,o.pin,o.frozen,o.out)
    else:
        print(json.dumps(audit(o.plan,o.pin,o.out,(o.report,o.replay_report)),sort_keys=True,allow_nan=False))

"""Cross the QKVZ and BA paths only on the short last segment of request-15.

The two earlier histories are reconstructed by switch24. Treat the extra
intervention as attributable only when both service states, both convolution
seeds, both Q/K/V gates and both output hashes have independent matches.
"""
import json
from pathlib import Path
import switch24 as sw
from switch24 import base,conv24,digest,private,check

HERE=Path(__file__).resolve().parent
TARGET=("request-15",65408)


def plan(h,f):
    cfg=sw.plan(h,f)
    cfg.pop("pin")
    for k in ("tail24.py","tail24_owner.sh"):
        cfg["sources"][k]=digest(HERE/k)
    cfg["tail"]=list(TARGET)
    return dict(cfg,pin=base.identity(cfg))


def replay(t,m,weights,row,prompt,previous):
    d,last=sw.replay(t,m,weights,row,prompt,previous)
    if (row["key"],row["start"])!=TARGET:
        return d,last
    from vllm_ascend.ops.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
    gdn=conv24._native()
    seq=prompt[row["start"]:]
    n=len(seq)
    check(n==row["q"]==128,"tail width")
    (oa,ta),(ob,tb)=row["loc"]
    norm=m.project(seq,offset=oa,total=ta)["norm_in"].contiguous()
    projections={}
    data={}
    for name,(offset,total) in base.interventions(row["loc"]).items():
        y=norm.new_zeros((total or n,5120))
        y[offset:offset+n].copy_(norm)
        z=m.gemm(y,m.weights["qkvz"],None)[offset:offset+n]
        projections[name]=dict(qkv=base.snap(t,z[:,:2560]),z=base.snap(t,z[:,2560:]))
        if name in ("A","R"):
            ba=m.gemm(y,m.weights["ba"],None)[offset:offset+n]
            data[name]=(z[:,:2560].contiguous(),ba[:,:12].contiguous(),ba[:,12:].contiguous())
    meta=_build_non_spec_chunked_prefill_metadata(None,t.tensor([0,n],device="cpu",dtype=t.int64),
                                                 norm.device,build_device_metadata=False)
    cube={}
    for qid in ("A","R"):
        for bid in ("A","R"):
            v=conv24.replay(data[qid][0],*data[bid][1:],previous[0],weights)
            values={k:base.snap(t,v[k][0]) for k in ("q","k","v","g","beta")}
            for sid,seed in zip(("A","R"),previous[1:]):
                x,state=gdn.DeviceOperator.fla_gdn_prefill(
                    **{k:v[k] for k in values},initial_state=seed.clone(),scale=128**-0.5,
                    prebuilt_meta=meta,fused_fwd=gdn._get_fla_gdn_prefill_op())
                cube[qid+bid+sid]=dict(values,initial=base.snap(t,seed[0]),
                    fla_out=base.snap(t,x[0]),final=base.snap(t,state[0]))
    d["tail"]=dict(cube=cube,prior_conv=base.snap(t,previous[0]),projection=projections)
    return d,last


def evaluate(record,traces):
    info=sw.explain(record,traces)
    if (info["key"],info["start"])!=TARGET:
        check("tail" not in record,"unexpected intervention")
        return info
    tail=record["tail"]
    p=tail["projection"]
    x=tail["cube"]
    check(set(x)=={a+b+c for a in "AR" for b in "AR" for c in "AR"},"incomplete cube")
    for idx,side in enumerate(("A","R")):
        trace=traces[idx][TARGET]["data"]
        check(tail["prior_conv"]==trace["conv_in_state"]["sha"],"conv history")
        check(all(value==record["project"][side][k] for k,value in p[side].items()),"QKVZ replay")
    def changes(a,b):
        return [k for k in a if a[k]!=b[k]]
    endpoints={s:all(value==tr[TARGET]["data"][k]["sha"] for k,value in x[s*3].items())
               for s,tr in zip(("A","R"),traces)}
    info["tail"]=dict(qualified=info["matched"] and all(endpoints.values()),service=endpoints,
        qkvz={label:changes(p[a],p[b]) for label,a,b in (
            ("native","A","R"),("offset_only","posA","posR"),("width_only","widthA","widthR"))},
        versus_AAA={name:changes(x["AAA"],v) for name,v in x.items()},
        reproduce_R_output=[name for name,v in x.items() if v["fla_out"]==x["RRR"]["fla_out"]],
        reproduce_R_state=[name for name,v in x.items() if v["final"]==x["RRR"]["final"]])
    return info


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
        audit=private(sw.audit,explain=evaluate)
        print(json.dumps(audit(o.plan,o.pin,o.out,(o.report,o.replay_report)),sort_keys=True,allow_nan=False))

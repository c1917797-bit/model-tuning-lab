"""Q32 free-schedule, native-return ALT shadow. No admission or worker ordering.

The ALT residual is forwarded on all 62 internal edges. Independent native
values alone reach the model at each boundary. Never time this diagnostic.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import alt_wave as alt
import audit_observe as observed
import obs_entry as base
from q64_audit import check, digest, read, closed
from wave_entry import PINS, private

HERE = Path(__file__).resolve().parent
SOURCE = "7c458aac5b90e4a88edb18a29cdbe6437a95167586786d13ac4ecb36330dbf86"
CONTROL_OWNER = "tw19-obs32a.FJ0XuUzu"
CONTROL_REPORT = "ec3a57355034351d9e4c68c1eb78822d3fde6f8411dca82f40d6faf4ab561b8a"
LENGTH = 32768
TW = ("tw_live.py","tw_stream.py","tw_capture.py","tw_lean.py")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def patch(source,pin,edits):
    check(sha(source)==pin, "shadow origin drift")
    body=source.decode("utf-8")
    for old,new in edits:
        check(body.count(old)==1,"shadow anchor drift "+old[:24])
        body=body.replace(old,new)
    compile(body,"<native-return>","exec")
    return body.encode()


# This digest binds the intercepted input batch before any model arithmetic
# to the independent sampler trace. No prompt or hidden-state values stored.
INPUTS = '''        from tw_observe import digest as prompt_key
        from hashlib import sha256
        positions=[]
        for i,rid in enumerate(list(b.req_ids)):
            if rid not in input_keys:
                prompt=self.requests[rid].prompt_token_ids
                check(len(prompt)==32768,"free input length")
                input_keys[rid]=prompt_key(prompt)
            positions.append([input_keys[rid],int(b.num_computed_tokens_cpu[i]),int(q[i+1]-q[i])])
        input_sha=sha256(json.dumps(positions,separators=(",",":")).encode()).hexdigest()
'''
STATUS = '''                                  failed=failed,inputs=input_sha,links=block.alt_links,
                                  returns=block.native_returns,origin="native",
                                  bits="".join("1" if v else "0" for v in status))),file=fp)'''


def native_return(source):
    return patch(source,SOURCE,[
        ('    cache={}', '    check(verify,"native return needs independent checks")\n'
                         '    input_keys={}\n    cache={}'),
        ('        block.first_step=number==0',INPUTS+'        block.first_step=number==0'),
        ('        self.alt_links=0','        check(verify,"native return requires verify")\n'
                                    '        self.native_returns=0\n        self.alt_links=0'),
        ('            self.compare(self.q,op(self.native,*args[1:],**kw))',
         '            native_q=op(self.native,*args[1:],**kw)\n'
         '            check(native_q.data_ptr()!=self.q.data_ptr(),"Q alias")\n'
         '            self.compare(self.q,native_q)'),
        ('        q,self.q=self.q,None\n        return q',
         '        self.q=None\n        self.native_returns+=1\n        return native_q'),
        ('            residual=out["res2"]',
         '            check(ref_res.data_ptr()!=out["res2"].data_ptr(),"residual alias")\n'
         '            residual=ref_res\n            self.native_returns+=1'),
        ('        self.normalized=out["norm2"].data_ptr()',
         '        check(self.native.data_ptr()!=out["norm2"].data_ptr(),"norm alias")\n'
         '        self.normalized=self.native.data_ptr()\n        self.native_returns+=1'),
        ('        return out["norm2"],None,residual','        return self.native,None,residual'),
        ('            check(self.pending_alt is None and self.alt_links==62 and',
         '            check(self.native_returns==127,"native return coverage")\n'
         '            check(self.pending_alt is None and self.alt_links==62 and'),
        ('                                  failed=failed)),file=fp)', STATUS),
    ])


# Take a host copy *before* the original sampling call. No second sampler,
# RNG update, logits processor or write to the original tensor is allowed.
RANKING = '''        ranking=None
        if rank==0:
            with torch.no_grad():
                scores=logits.detach().cpu().float()
                if scores.dim()!=2 or scores.shape[-1]<2:
                    raise RuntimeError("unsupported logits shape")
                top,ids=torch.topk(scores,2,dim=-1,largest=True,sorted=True)
                ranking=[]
                for values,keys in zip(top.tolist(),ids.tolist()):
                    gap=values[0]-values[1]
                    ranking.append([digest(keys[:1]),digest(keys[1:]),
                                    gap if 0<=gap<float("inf") else None])
                del scores,top,ids
'''


def sampler(source):
    return patch(source,PINS["tw_observe.py"],[
        ('        out = old(self,logits,spec_decode_metadata)',
         RANKING+'        out = old(self,logits,spec_decode_metadata)'),
        ('dict(step=serial,rank=rank,rows=rows,results=results)',
         'dict(step=serial,rank=rank,rows=rows,results=results,ranking=ranking)'),
    ])


class Sources:
    def __init__(self,folder):
        self.pins=alt.variant(folder)
        self.files={k:(folder/k).read_bytes() for k in TW}
        check(all(sha(x)==self.pins[k] for k,x in self.files.items()),"ALT site drift")
        self.files["tw_live.py"]=native_return(self.files["tw_live.py"])
        self.files["tw_observe.py"]=sampler((HERE/"tw_observe.py").read_bytes())
        self.rendered={k:sha(x) for k,x in self.files.items()}

    def __truediv__(self,key):
        blob=self.files[key]
        return SimpleNamespace(read_bytes=lambda:blob)


def spec(role,length):
    check(role=="Bobs" and length==LENGTH,"Q32 Bobs only")
    doc=base.spec(role,length)
    weave=doc["plugins"][-1]
    check(weave["key"]=="q38_weave","unexpected deployment")
    weave["files"].append("tw_lean.py")
    weave["env"]["Q38_WEAVE_MODE"]="verify"
    return doc


def configure(ctx,folder):
    sources=Sources(folder)
    ctx.variant=folder
    ctx.variant_pins=sources.pins
    ctx.rendered=sources.rendered
    ctx.mp=SimpleNamespace(stage=private(ctx.mp.stage,HERE=sources))
    return ctx


def expected(ctx,root,role,port):
    render=private(base.expected,spec=spec,SOURCES=ctx.rendered,__file__=__file__)
    plan,files=render(ctx,root,role,port)
    args=plan["argv"]
    env=plan["plugin_env"]
    check(args[args.index("--max-model-len")+1]=="33280" and
          args[args.index("--gpu-memory-utilization")+1]=="0.94" and
          plan["plugin_hashes"]==ctx.rendered and env["Q38_WEAVE_MODE"]=="verify" and
          "Q38_WAVE" not in env and "Q38_LAYOUT" not in env and
          env["VLLM_PLUGINS"]==ctx.h.BASE+",q38_observe,q38_weave","observer contamination")
    plan.update(native_return=True,alt_base=alt.ALT,reused_A=CONTROL_OWNER,
                reused_receipt_sha256=CONTROL_REPORT)
    return plan,files


run=private(base.run,expected=expected)


def setup(helpers):
    for k in ("tw_observe.py","obs_entry.py","audit_observe.py","free_compare.py",
              "q64_audit.py","q64_live.py"):
        check(digest(HERE/k)==PINS[k],"observation dependencies drifted "+k)
    ctx=base.setup(helpers,LENGTH,None)
    root=helpers.parent
    receipt=root/"tw19obs"/"tw19-obs32b-audit.json"
    check(digest(receipt)==CONTROL_REPORT,"control receipt drift")
    a=observed.arm(ctx,ctx.scope/CONTROL_OWNER,"Aobs")
    check(read(receipt)["Aobs"]==json.loads(json.dumps(a["summary"])),"control changed")
    return configure(ctx,root/"tw19altlive"),a


def intercepts(layout):
    selected={}
    for step,rows in enumerate(layout,1):
        p,c,d,g=observed.geometry(rows,LENGTH)
        if p and d and 7168<=c+g<=8064 and (c+g)%2==0 and max(r[2] for r in rows)>256:
            selected[step]=sha(json.dumps([r[:3] for r in rows],separators=(",",":")).encode())
    check(selected,"no mixed frames")
    return selected


def coverage(trace,selected):
    check(len(trace)==len(selected),"return coverage")
    for j,(event,inputs) in enumerate(zip(trace,selected.values()),1):
        check(event["step"]==j and event["inputs"]==inputs and event["origin"]=="native"
              and event["links"]==62 and event["returns"]==127 and event["bits"]=="1"*189
              and event["failed"]==[],"shadow input, residual chain, return or equality drift")


def sampling(a,b,frames,selected,details):
    """Match original pre-sampling rows, including unaccepted and clipped drafts."""
    check(len(frames)==len(b["layout"]),"score step coverage")
    offsets=[]
    for step,(frame,rows) in enumerate(zip(frames,b["layout"]),1):
        start=[]
        total=0
        for row in rows:
            start.append(total)
            total+=1+row[3]
        offsets.append(start)
        entries=frame["ranking"]
        check(frame["step"]==step and frame["rows"]==rows and len(entries)==total,
              "score width, step or slot drift")
        for first,second,gap in entries:
            check(len(bytes.fromhex(first))==len(bytes.fromhex(second))==32 and first!=second
                  and type(gap) in (float,int) and math.isfinite(gap) and gap>=0,
                  "nonfinite or malformed pre-sampling scores")

    history=Counter()
    first_diff=Counter()
    gaps=[]
    for i,(case,events,key) in enumerate(zip(b["rows"],b["events"],observed.fc.KEYS)):
        seen=details.get(key)
        for j,event in enumerate(events):
            step=event.step
            k=offsets[step-1][event.slot]+int(event.role=="bonus")
            first,second,gap=frames[step-1]["ranking"][k]
            target=observed.token_hash(case["ids"][j:j+1])
            status=("first" if target==first else "tied_second" if target==second and gap==0
                    else "other")
            history[status]+=1
            if seen is None or j+1!=seen["first_difference"]:
                continue
            anchor=observed.token_hash(a["rows"][i]["ids"][j:j+1])
            was="first" if anchor==first else "second" if anchor==second else "outside_top2"
            prompt=frames[step-1]["rows"][event.slot][0]
            exposures=[s for s in selected if s<=step and any(r[0]==prompt for r in b["layout"][s-1])]
            seen.update(shadow_token_rank=status,A_token_in_shadow=was,raw_top2_gap=gap,
                        intercepted_at_difference=step in selected,
                        intercepted_in_prefix=len(exposures),
                        last_intercept_step=exposures[-1] if exposures else None)
            first_diff[was]+=1
            gaps.append(gap)
    check(sum(history.values())==34*512 and len(gaps)==len(details),"sample coverage")
    return dict(pre_sample_token_rank=history,first_difference_A_token_rank=first_diff,
                first_difference_median_gap=median(gaps) if gaps else None,
                ranking_aligned=not history["other"])


def audit(ctx,a,owner):
    inspector=alt.depth.implementation(ctx)
    def verify(root,pins,hits,mode):
        # The old observer has a fixed measure argument. Require the exact
        # verify plan and verify all traces with the pinned ALT inspector.
        check(mode=="measure" and pins==ctx.rendered and
              read(root/"ENTRY_PLAN.json")["plugin_env"]["Q38_WEAVE_MODE"]=="verify",
              "shadow deployment drift")
        return inspector.inspect_workers(root,{k:pins[k] for k in TW},hits,"verify")
    svc=SimpleNamespace(closed=closed,inspect_workers=verify)
    entry=SimpleNamespace(expected=expected,q64=base.q64)
    b=private(observed.arm,svc=svc,entry=entry)(ctx,owner,"Bobs")
    result=observed.comparison(a,b,True)
    selected=intercepts(b["layout"])
    summary=b["summary"]
    check(len(selected)==summary["eligible_steps"] and
          summary["weave"]["same_input_boundary_checks"]==4*189*len(selected),"check count")
    root=owner/"Bobs"
    for rank in range(4):
        path=root/"q38_weave"/f"rank-{rank}.jsonl"
        blob=path.read_bytes()
        check(sha(blob)==summary["weave"]["trace_sha256"][path.name],"changed worker evidence")
        coverage([json.loads(r) for r in blob.splitlines()[1:]],selected)
    path=root/"q38_observe"/"sample-0.jsonl"
    blob=path.read_bytes()
    check(sha(blob)==summary["trace_sha256"][path.name],"changed sampler evidence")
    frames=[json.loads(r) for r in blob.splitlines()[1:]]
    scores=sampling(a,b,frames,selected,result["differences"])
    return dict(Aobs=a["summary"],Bobs=summary,comparison=result,scores=scores,
                slot_base=0,token_base=1,step_base=1,bs=32,length=LENGTH,output=512,
                native_returns=4*127*len(selected),packed_residual_links=4*62*len(selected),
                selected_inputs_sha256=sha(json.dumps(selected,separators=(",",":")).encode()),
                all_observed_boundaries_equal=True,native_return_only=True,
                raw_sampler_coverage_passed=scores["ranking_aligned"],
                formal_performance=False,numerical_gate_passed=False,same_schedule_certified=False,
                causal_attribution=False,
                limitation="Shadow computation, instrumentation and free scheduling may change "
                           "batch geometry and native state outside intercepted projections.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("--helpers",required=True,type=Path)
    parser.add_argument("--owner",type=Path)
    args=parser.parse_args()
    check((args.action=="audit")==(args.owner is not None),"only audit requires --owner")
    ctx,a=setup(args.helpers.resolve(strict=True))
    if args.action=="run":
        run(ctx,"Bobs")
        return
    if args.action=="plan":
        plan,_=expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        check(base.q64.sha_env(ctx.env)==ctx.env_sha,"base environment")
        doc=dict(plan_only=True,authorized_run=False,length=LENGTH,bs=32,output=512,
                 launcher_sha=plan["launcher_sha"],plugins=plan["plugin_env"]["VLLM_PLUGINS"],
                 reused_A=a["summary"]["owner"],pins=plan["plugin_hashes"])
    else:
        doc=audit(ctx,a,args.owner.resolve(strict=True))
    print(json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False))
    if args.action=="audit" and not doc["raw_sampler_coverage_passed"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()

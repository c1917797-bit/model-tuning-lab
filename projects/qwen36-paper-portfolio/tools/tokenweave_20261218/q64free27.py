"""Free Q64 paired observations with no API sort or historical sampler guidance.

Use in tw19wd under a separate MAIN owner for each run. Aobs and Bobs take
--helpers D/pressure02 --frozen FILE --coverage-pin SHA (tw26-lv-coverage.json).
For audit add --owner OWNER and on Bobs add --control A_OWNER. Only audit
reads the previous validation and timing streams for the focus comparison.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace as NS

import long26_order as q
import trace26 as t
from long26_order import base, check, digest, p, private, s, sha

HERE=Path(__file__).resolve().parent
OBS=p.free.obs
KEY="request-13"
I=OBS.fc.KEYS.index(KEY)
POSITION=27
LIMIT=48
LENGTH=65536
PINS={"probe23.py":"0e56fd106358106348c2d27ba6daaf2d671ed38dc06d5a339001484b7a32edfd",
      "long26_order.py":"33f4177574a6d5908200490df5e920e8bef6a7859d2d7a29eb0dfcd15a3c81a1",
      "trace26.py":"02a8482c12a14f36e3bce26fd95580d9bd3807d9ab529d77cd202189b6a4cd92",
      "trace26_probe.py":"fbdd5c4f5a8186c2d9293af97b90fad4f883ca8e4cd32cea91a1a03c147ecf4a",
      "first22_probe.py":p.free.PROBE,"stack_order64b22.py":p.WRAPPER}
# Attach to the same rank-zero observation as first22. Never re-run the sampler.
# The transient CPU score copy is used solely to read the chosen raw score.
TOP='''
        values,indices=torch.topk(y[j].float(),2,largest=True,sorted=True)
        a,b=values.tolist()
        ids=indices.tolist()
        record["scores"][-1].update(top1=digest(ids[:1]),top2=digest(ids[1:]),
             high=a,second=b,margin=a-b,ties=int((z==a).sum()),_cpu=z)
'''
PICK='''
        for r,i in zip(point["scores"],tokens[point["slot"]]):
            z=r.pop("_cpu")
            _check21(0<=i<len(z) and _math22.isfinite(float(z[i])),"choice ABI")
            r.update(choice=digest([i]),selected=float(z[i]))
'''


def render(source,prompt):
    check(re.fullmatch("[0-9a-f]{64}",prompt),"prompt digest")
    body=p.render(source)
    raw=p.blob(HERE/"trace26_probe.py")
    check(sha(raw)==PINS["trace26_probe.py"],"trace drift")
    ext=raw[raw.index(b"def _snapshot26("):].replace(b"32768",b"65536")
    ext=t.w.free21.patch(ext,sha(ext),[
        ("    # Hash actual","    if previous>=_LIMIT27:\n        return None\n    # Hash actual"),
        ("    return record",TOP+"    return record"),
        ("def _commit26(point,results):","def _commit26(point,results,tokens):"),
        ("    return point",PICK+"    return point")])
    body=t.w.free21.patch(body,p.OBSERVER,[
        ('    active=_Context22("first22",default=None)','    active=_state26'),
        ("        out = old(self,logits,spec_decode_metadata)",
         "        point27=_snapshot26(self,rows,logits,meta) if rank==0 else None\n"
         "        out = old(self,logits,spec_decode_metadata)"),
        ("rows=rows,results=results)",
         "rows=rows,results=results,trace27=_commit26(point27,results,tokens) if rank==0 else None)")])
    body+=(f"\n_PROMPT26={prompt!r}\n_LIMIT27={LIMIT}\n_check21=_check22\n"
           "_state26=_Context22('trace27',default=None)\n").encode()+ext
    compile(body,"<tw_observe.q64free27>","exec")
    return body


STACK=NS(STACK=q.MANIFEST,SITE=q.m.SITE,
         deployment=private(s.deployment,SITE=q.m.SITE,STACK=q.MANIFEST))
spec=private(p.spec,stack=STACK)
expected=private(p.expected,spec=spec,__file__=__file__)
run=private(base.run,expected=expected)


def setup(h,frozen,pin):
    check(re.fullmatch("[0-9a-f]{64}",pin),"coverage pin")
    for name,value in {**s.PINS,**PINS}.items():
        check(digest(HERE/name)==value,"source drift "+name)
    check(all(Path(mod.__file__).resolve()==HERE/(mod.__name__+".py") for mod in (p,q,t)),
          "import origin")
    ctx=base.setup(h,LENGTH,frozen)
    check(len(ctx.prompts)==34 and all(len(r)==LENGTH for r in ctx.prompts) and
          base.q64.sha_env(ctx.env)==ctx.env_sha,"frozen payload or environment")
    deploy=h.parent/"tw26c64"
    doc=q.m.deploy(h.parent/"tw23guard64",deploy,False)
    check(doc["manifest_sha256"]==q.MANIFEST and doc["long26_parent"]==q.old.MANIFEST,
          "Q64 variant")
    ctx.prompt=OBS.token_hash(ctx.prompts[I])
    observer=render(p.blob(HERE/"tw_observe.py"),ctx.prompt)
    private(p.stage,render=lambda source:observer,OBSERVER=sha(observer),stack=STACK)(ctx,deploy)
    receipts=q.bind(ctx,h,frozen,pin,doc)
    check(ctx.length==LENGTH and ctx.prior["verification_only"] and ctx.prior["verified_direct"]>0,
          "prior binding")
    return ctx,receipts


def inspect(ctx,owner,role,receipts):
    first=private(p.free.first.audit,render=lambda source:render(source,ctx.prompt))
    projected=private(p.projection,OBSERVER=ctx.rendered["tw_observe.py"])
    direct=private(s.check_direct,receipts=receipts)
    get=private(p.inspect,expected=expected,stack=STACK,first_audit=first,
                projection=projected,coverage_functions=lambda:(None,direct))
    arm,init,frames=get(ctx,owner,role)
    keys={r["prompt"]:k for k,r in init["records"].items()}
    admission=list(dict.fromkeys(keys[key] for f in arm["layout"] for key,*_ in f))
    check(len(admission)==34 and admission[:2]==OBS.fc.KEYS[:2] and set(admission)==set(OBS.fc.KEYS),
          "first appearance")
    arm["summary"]["first_seen_worker"]=admission[2:]
    arm["summary"]["http_submit_order"]=sorted(OBS.fc.KEYS[2:],key=lambda k:
                                              arm["rows"][OBS.fc.KEYS.index(k)]["submit"])
    rows=trace(ctx,owner/role,arm,init["records"][KEY])
    arm["summary"]["focus"]=dict(key=KEY,positions=len(rows),position=POSITION,
          first=public(rows[0]),at_27=public(rows[POSITION-1]),
          digest=sha(json.dumps(rows,sort_keys=True,allow_nan=False).encode()),
          roles=dict(Counter(r["role"] for r in rows)),
          prefill_history=init["records"][KEY]["history"])
    return (arm,init,frames),rows


validate=private(t.validate,s=NS(Q32=LENGTH))


def ranked(record,row):
    choice=row["choice"]
    top,second,score,margin=(record[k] for k in ("high","second","selected","margin"))
    ties=record["ties"]
    check(all(type(x) in (float,int) and math.isfinite(x) for x in (score,top,second,margin))
          and score<=top and top>=second and margin==top-second
          and type(ties) is int and 1<=ties<=row["width"] and (top==second)==(ties>=2)
          and all(re.fullmatch("[a-f0-9]{64}",record[k]) for k in ("top1","top2"))
          and record["top1"]!=record["top2"] and record["choice"]==choice
          and (choice!=record["top1"] or score==top) and (choice!=record["top2"] or score==second)
          and (choice==record["top1"] or score<=second),"raw score summary")
    row.update({k:record[k] for k in ("top1","top2","high","second","margin","selected","ties")})
    row["choice_at_raw_max"]=top==score


def trace(ctx,root,arm,first):
    rows=[]
    for rank in range(4):
        path=root/"q38_observe"/f"sample-{rank}.jsonl"
        raw=p.blob(path)
        check(sha(raw)==arm["summary"]["trace_sha256"][path.name],"sampler drift")
        for line in raw.splitlines()[1:]:
            frame=json.loads(line)
            slots=[i for i,(prompt,start,n,_) in enumerate(frame["rows"])
                   if prompt==ctx.prompt and start+n>=LENGTH]
            point=frame["trace27"]
            check((point is not None)==(rank==0 and bool(slots) and len(rows)<LIMIT),"score coverage")
            if point is None:
                continue
            check(slots==[point["slot"]],"prompt row")
            current=validate(dict(frame,witness26=None),point,arm["events"][I],
                             arm["rows"][I]["ids"],len(rows),ctx.prompts[I][-1],ctx.prompt)
            for x,r in zip(point["scores"],current):
                ranked(x,r)
                e=arm["events"][I][r["position"]-1]
                r.update(width_batch=e.width,total_rows=e.rows,mixed=e.mixed,accepted=e.accepted,
                         query_count=e.length,start=e.start)
                if r["position"]==1:
                    check(x["hidden"]==first["hidden"] and x["logits"]==first["logits"] and
                          all(x[k]==first[k] for k in ("top1","top2","choice","margin")),
                          "first score disagreement")
            rows.extend(current)
    check(LIMIT<=len(rows)<=LIMIT+1 and len({(r["dtype"],r["width"]) for r in rows})==1,
          "trace length or ABI")
    return rows[:LIMIT]


def public(r):
    return {k:v for k,v in r.items() if k not in
            ("choice","draft","hidden","logits","prefix","top1","top2")}


def scan(left,right):
    x,y=left[0][0],right[0][0]
    a,b=left[1],right[1]
    check(len(a)==len(b)==LIMIT and all(
          (m["position"],m["dtype"],m["width"])==(n["position"],n["dtype"],n["width"])
          for m,n in zip(a,b)),"scope")
    first=OBS.fc.first_diff
    different=first(x["rows"][I]["ids"],y["rows"][I]["ids"])
    count=min(LIMIT,different or LIMIT)
    check(first([r["choice"] for r in a],[r["choice"] for r in b])==
          (different if different and different<=LIMIT else None),"SSE divergence")
    def delta(k):
        return first([r[k] for r in a[:count]],[r[k] for r in b[:count]])
    fields=("hidden","logits","choice","role","draft","accepted","step","slot","offset",
            "total_rows","width_batch","mixed","prefix","start")
    changed={k:delta(k) for k in fields}
    def pair(j):
        m,n=a[j-1],b[j-1]
        return dict(position=j,same_earlier_ids=not different or different>=j,
                    same_top_set={m["top1"],m["top2"]}=={n["top1"],n["top2"]},
                    equal={k:m[k]==n[k] for k in fields},A=public(m),C=public(n))
    indices=sorted({1,POSITION-1,POSITION,POSITION+1,count,changed["hidden"] or 1,
                    changed["logits"] or 1})
    return dict(first_difference=different,prior_ids_equal_up_to=count-1,
                per_request_prefix_first_changes=changed,context_is_not_fixed=True,
                samples=[pair(i) for i in indices],raw_scores_before_processing=True,
                choice_not_raw_max=[sum(not r["choice_at_raw_max"] for r in arm) for arm in (a,b)],
                same_inputs_or_schedule_proven=False,causal_attribution=False)


def historical(ctx,arm):
    """Audit-only evidence. The runs never see old choices or arrival order."""
    def read(owner,role):
        folder=ctx.scope/owner
        check(not folder.is_symlink() and (folder/"exit_code").read_text().strip()=="0",
              "historical owner")
        path=folder/role/"client"
        doc=OBS.fc.read(path/"CLIENT_RESULT.json")
        check(not doc["error"] and len(doc["measured"])==32 and
              doc["measured"][I-2]["key"]==KEY,"historical client")
        case=OBS.fc.case(path/KEY,doc["measured"][I-2],LENGTH,True)
        check(case["request"]==arm["rows"][I]["request"],"different request")
        return case["ids"]
    baseline=read(ctx.baseline,"native")
    prior=[read(owner,"candidate") for owner in ("tw26-lv.wqyNUjTF","tw26-lm.LYqUAkCe")]
    first=OBS.fc.first_diff
    check(all(first(baseline,y)==POSITION for y in prior) and first(*prior)==160,
          "historical first split")
    ids=arm["rows"][I]["ids"]
    return dict(first_against_A1=first(baseline,ids),first_against_V=first(prior[0],ids),
                first_against_M=first(prior[1],ids),reproduced_27=ids[:POSITION]==prior[0][:POSITION],
                matched_A1_through_27=ids[:POSITION]==baseline[:POSITION])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("role",choices=("Aobs","Bobs"))
    for name in ("helpers","frozen","owner","control"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True),
                          required=name in ("helpers","frozen"))
    cli.add_argument("--coverage-pin",required=True)
    opt=cli.parse_args()
    check((opt.action=="audit")==bool(opt.owner) and
          (opt.action=="audit" and opt.role=="Bobs")==bool(opt.control),"audit owner or control")
    ctx,receipts=setup(opt.helpers,opt.frozen,opt.coverage_pin)
    if opt.action=="run":
        run(ctx,opt.role)
        return
    out=dict(role=opt.role,free_admission=True,causal_attribution=False,formal=False,
             formal_performance=False,numerical_gate_passed=False,observer=ctx.rendered["tw_observe.py"],
             prior=ctx.prior,launcher=digest(__file__),length=LENGTH,limit=LIMIT,request=KEY)
    if opt.action=="plan":
        plan,_=expected(ctx,Path("/plan")/opt.role,opt.role,1)
        out.update(plan_only=True,plugins=plan["plugin_hashes"],env=plan["plugin_env"])
    else:
        live=inspect(ctx,opt.owner,opt.role,receipts)
        arm=live[0][0]
        out[opt.role]=arm["summary"]
        out[opt.role]["historical"]=historical(ctx,arm)
        if opt.control:
            ref=inspect(ctx,opt.control,"Aobs",receipts)
            out["Aobs"]=ref[0][0]["summary"]
            out["Aobs"]["historical"]=historical(ctx,ref[0][0])
            out.update(p.compare(ref[0],live[0]),focus_scan=scan(ref,live))
            out["focus_projection"]={str(pos):p.contrast(ref[0][2][KEY,pos],live[0][2][KEY,pos])
                                      for pos in p.fx.ANCHORS23}
    print(json.dumps(out,sort_keys=True,allow_nan=False))
    if "full" in out and (out["full"]["measured_exact"]!=32 or out["full"]["warm_exact"]!=2
            or out["Bobs"]["uncovered_rows"] or out["Bobs"]["vtc22"]["unverified_shape_layer_count"]):
        raise SystemExit(2)


if __name__=="__main__":
    main()

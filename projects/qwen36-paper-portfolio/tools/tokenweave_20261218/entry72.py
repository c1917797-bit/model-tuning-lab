"""S72. Separate, controlled native Q32 probe with the S69 candidate pool.

R is deliberately ineligible for A/B timing. No input order, sampler,
cache data or answer is taken from the previous services. Restore their
sealed traces only in the reader, without changing either owner.
"""
import argparse
import json
from pathlib import Path
import re
import sys

import cache41
import compare64
import depth62
import focus71
import pool72
import read69
import state69 as parent
from state69 import check, digest, encoded, f, private

ROOT = Path(__file__).resolve().parent
OLD = parent.ROOT
TAG = "tw72-p32"
ROLE = "Aobs"
NATIVE = "tw69-f1a.DwFzXn27"
CANDIDATE = "tw69-f1b.rzj14RAU"
OPTION = "--num-gpu-blocks-override"
BLOCKS = 892
OLD_A = "5c54ff64717cbfa0db9e3bfcb5e187957f7fe10ab95dc33b912847257e05c88d"
OLD_B = "5bfdcc3f553f7b5e1abe0eff72feda243b82b476117e3b813205266223a8fdc9"
LAUNCH = "a413ab917163df8ee318a0e83f748315625352c9e0abbfe0dbbf49caa6b9c936"


def expected(ctx, root, role, port):
    check(role == ROLE and ctx.prior is None, "native only")
    plan, tree = parent.expected(ctx, root, role, port)
    argv = plan["argv"]
    check(isinstance(argv,list) and not any(
        item.split("=")[0].replace("_","-") == OPTION for item in argv), "duplicate override")
    return dict(plan, argv=[*argv,OPTION,str(BLOCKS)],
                original_launcher_sha=plan["launcher_sha"],launcher_sha=digest(__file__)),tree


def reference(d):
    check(d == ROOT.parent == OLD.parent and OLD.name == "tw69-fia.vaTsC2S9"
          and Path(pool72.__file__).resolve().parent==ROOT
          and Path(focus71.__file__).resolve().parent==ROOT
          and all(Path(m.__file__).resolve().parent == OLD for m in
                  (cache41,compare64,depth62,read69)), "reader scope")
    check(digest(OLD/"launch.sha256")==LAUNCH
          and digest(OLD/"Aobs.json")==OLD_A and digest(OLD/"Bobs.json")==OLD_B
          and (OLD/"relay69/exit").read_bytes()==(OLD/"Bobs.exit").read_bytes()==b"2\n"
          and (OLD/"Aobs.exit").read_bytes()==b"0\n","prior diagnostic")
    owners = dict(Aobs=d.parent/NATIVE,Bobs=d.parent/CANDIDATE)
    for role,owner in owners.items():
        check(owner == owner.resolve(strict=True) and f.read(OLD/(role+".start"))["owner"]==owner.name
              and (owner/"exit_code").read_bytes()==b"0\n", "unsealed service")
    pair = pool72.pair(pool72.read(owners["Aobs"]/"Aobs"),pool72.read(owners["Bobs"]/"Bobs"))
    check((pair["blocks_A"],pair["blocks_B"],pair["per_request"])==(924,BLOCKS,47),
          "unexpected capacity pair")
    ctx,plans = parent.pair(d/"pressure02")
    check(encoded(plans)==(OLD/"plan.json").read_bytes(), "prior plan")
    new,_=expected(ctx[ROLE],Path("/plan/Aobs"),ROLE,1)
    orig=plans[ROLE]
    check(new==dict(orig,argv=orig["argv"]+[OPTION,str(BLOCKS)],
                    original_launcher_sha=orig["launcher_sha"],launcher_sha=digest(__file__)),
          "native drift")
    return ctx,owners,dict(action="controlled_native",native_clock_override=False,
        native_capacity_override=True,formal=False,numerical_gate_passed=False,
        timing_authorized=False,policy=pair,tag=TAG,entry=new,
        sealed=dict(A=OLD_A,B=OLD_B),sources={n:digest(ROOT/n) for n in
                                             ("entry72.py","pool72.py","focus71.py")})


def stamp(ctx,owner):
    check(owner==owner.resolve(strict=True) and owner.parent==ctx.scope
          and re.fullmatch(re.escape(TAG)+r"\.[a-zA-Z0-9]{8}",owner.name),
          "control owner")
    return encoded(dict(owner=owner.name,role="R",run_role=ROLE,env=ctx.env_sha,
                        plan=digest(ROOT/"plan.json"),launch=digest(ROOT/"launch.sha256")))


def reopen_control(ctx,owner):
    check((ROOT/"R.start").read_bytes()==stamp(ctx,owner),"control stamp")
    inventory = ROOT/"R.evidence"
    parent.once(inventory,f.inventory(owner))
    f.check_list(owner,inventory,full=True)
    view = private(f.observed,expected=expected,c=parent.s.v.receipt_functions())(ctx,owner,ROLE)
    check([x["cached"] for x in view.arm["rows"]]==[0]+[16128]*33 and
          sum(step[1] for step in view.arm["steps"])==532480 and
          cache41.LENGTH==32768, "S42 input or APC")
    root=owner/ROLE
    data=cache41.audit(root,view.arm)
    depth=depth62.audit(root,view.arm,data)
    names={f.OBS.token_hash(row):name for row,name in zip(ctx.prompts,f.KEYS,strict=True)}
    check(len(names)==34,"prompt identity")
    rows=compare64.audit(root,view.arm,data,names)
    taps=read69.audit(root,view.arm,data,rows)
    summary=dict(owner=owner.name,inventory=digest(inventory),cache=data["summary"],depth=depth,
                 row_checks=rows["summary"],tap69=taps["summary"],coverage=view.info["coverage"])
    return view,data,summary,rows,taps


def native_comparison(a,r):
    """Only native vs native. Never impersonate a candidate for this check."""
    left,right=a[3],r[3]
    x,y=a[4],r[4]
    check(left["candidate"] is right["candidate"] is False
          and left["owner"] != right["owner"],"native comparison")
    end,stop=compare64._common(left,right)
    steps=[i for i in x["selected"] if i<end]
    check(steps==[i for i in y["selected"] if i<end], "native step coverage")
    result=[]
    for i in steps:
        for rank in range(4):
            for j,layer in enumerate(read69.LAYERS):
                c,d=x["batches"][rank][i][j],y["batches"][rank][i][j]
                inputs,tables,scores=read69._changes(c,d)
                result.append(dict(step=i+1,rank=rank,layer=layer,input_differences=len(inputs),
                                   page_differences=len(tables),
                                   changed_rows=[2*slot+k for _,slot,k in scores]))
    return dict(prefix_steps=end,stop=stop,paired_steps=len(steps),calls=result,
                request20=parent.s.profile(a[0],r[0]),causal_attribution=False)


def compare_mappings(a,b):
    """KV and recurrent address mappings together, independently from contents."""
    per_rank=[]
    for rank in range(4):
        docs=[]
        for path in (a,b):
            with (path/"q38_cache41"/f"rank-{rank}.jsonl").open("rb") as stream:
                next(stream)
                docs.append([(v["layout"],v["slots"],v["sequence"],v["states"])
                             for v in map(json.loads,stream)])
        count=0
        diff={k:[] for k in ("combined_slots","sequence","state")}
        for i,(l,r) in enumerate(zip(*docs),1):
            if l[0]!=r[0]:
                break
            count=i
            for j,key in enumerate(diff,1):
                if l[j]!=r[j]:
                    diff[key].append(i)
        per_rank.append(dict(rank=rank,layout_prefix=count,**{
            k:dict(count=len(v),first=v[0] if v else None,last=v[-1] if v else None)
            for k,v in diff.items()}))
    return per_rank


def audit(d,ctx,owners,plan,owner):
    prior=parent.audit(d/"pressure02",ctx,"Bobs",owners["Bobs"])
    check(encoded(prior)==(OLD/"Bobs.json").read_bytes() and prior["diagnostic_exit"]==2,
          "S69 audit mismatch")
    a,b=[parent.reopen(ctx[role],owners[role],role) for role in ("Aobs","Bobs")]
    control=pool72.checked_control(pool72.read(owner/ROLE),plan["policy"])
    r=reopen_control(ctx[ROLE],owner)
    comparison=f.compare(r[0],b[0])
    profile=parent.s.profile(r[0],b[0])
    raw=cache41.compare(r[1],b[1])
    first=parent.b.first_by_layer(r[0],b[0],r[1],b[1])
    check(bool(first)==bool(raw["differences"]),"cache comparison")
    rows=compare64.compare(r[3],b[3])
    focus=focus71.compare(r[4],b[4])
    gates=dict(coverage=all(comparison["gates"].values()),
               cache=first is None and r[2]["depth"]["ok"] and b[2]["depth"]["ok"],
               sampler=all(v["count"]==0 for v in profile.values()),
               rows=rows.get("exact") is True,observed_fia=focus["exact"] is True,
               capacity=control["capacity_match"])
    return dict(owner=owner.name,control=control,observations=r[2],gates=gates,
                original_A_B_unchanged=True,original_exit=2,comparison=comparison,
                request20=profile,first_by_layer=first,rows=rows,focus=focus,
                native_only=native_comparison(a,r),
                original_map=compare_mappings(owners[ROLE]/ROLE,owners["Bobs"]/"Bobs"),
                controlled_map=compare_mappings(owner/ROLE,owners["Bobs"]/"Bobs"),
                diagnostic_exit=0 if all(gates.values()) else 2,formal=False,
                timing_authorized=False,numerical_gate_passed=False,full_state_credit=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("evidence",type=Path)
    parser.add_argument("owner",type=Path,nargs="?")
    args=parser.parse_args()
    check(bool(args.owner)==(args.action=="audit"),"arguments")
    d=args.evidence.resolve(strict=True)
    ctx,owners,plan=reference(d)
    if args.action=="plan":
        sys.stdout.buffer.write(encoded(plan))
        return 0
    check((ROOT/"plan.json").read_bytes()==encoded(plan),"plan drift")
    if args.action=="run":
        a=ctx[ROLE]
        with (ROOT/"R.start").open("xb") as file:
            file.write(stamp(a,a.h.owner_dir()))
        private(f.base.run,expected=expected)(a,ROLE)
        return 0
    result=audit(d,ctx,owners,plan,args.owner)
    sys.stdout.buffer.write(encoded(result))
    return result["diagnostic_exit"]


if __name__=="__main__":
    sys.exit(main())

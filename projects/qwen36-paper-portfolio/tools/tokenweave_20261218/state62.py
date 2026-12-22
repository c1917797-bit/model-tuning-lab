"""S62 reopens the original S60 A after independent block-transition checks.

Reuse the identical S60 B observer and entry plan. S60 raw depth errors
are retained, including the original comparison. No lossless or time credit.
"""
import argparse
import os
from pathlib import Path
import re
import sys

import state60 as s
from state60 import f, encoded, check, digest, private
import cache41
import depth62

HOME = Path(__file__).resolve().parent
NATIVE = "tw60-c1a.XBCWi3SF"
PINS = {
    "launch.sha256":"2d9d5d05f67e8e38e35cfae3879f61030de244ee346e4d52365ed0b93e26a425",
    "Aobs.start":"41ac626cf47ab9dab2c6a737a1b2cd29601a3c8a6daae22a1db3770ac82896c6",
    "Aobs.json":"e299100eb9737cfea683622d6ec3384fbffb1cd5631581318172413ea445412f",
    "Aobs.evidence":"282660632041fea48ed4bf665253047b6a58c922972e9629e6e6af2b9801e96a",
}
RUNTIME = {
    "patch/worker/patch_mamba_utils.py":"a54ad360d5e377e19b50e6bf8bd467fca4ea6e8b330f5f88b1ae99c963b29ec6",
    "worker/model_runner_v1.py":"7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e",
    "ops/triton/mamba/postprocess.py":"e9c7343b8b4dca0efd0c9372fbb10bc65132269c0d078a9ab780296770a5ae9b",
}


def plan(helpers):
    d = helpers.parent
    orig = d/"tw60-state.9idZHFgG"
    source = Path(os.environ["Q38_S62_ASCEND"])
    check(orig == s.ROOT and HOME.parent == d and HOME != orig and
          Path(depth62.__file__).resolve().parent == HOME and
          Path(cache41.__file__).resolve().parent == orig, "stage mix")
    for folder,pins in ((orig,PINS),(source,RUNTIME)):
        for path,pin in pins.items():
            check(not (folder/path).is_symlink() and digest(folder/path)==pin, "source "+path)
    check(all((orig/k).read_bytes()==b"2\n" for k in ("relay60/exit","Aobs.exit"))
          and not (orig/"Bobs.start").exists(), "unexpected prior state")
    f.check_list(orig, orig/"launch.sha256", full=False)
    contexts,entries = s.pair(helpers)
    check((orig/"plan.json").read_bytes()==encoded(entries), "plan drift")
    owner=d.parent/NATIVE
    a,left,control=s.reopen(contexts["Aobs"],owner,"Aobs")
    prior = f.read(orig/"Aobs.json")
    check(all(prior[k]==value for k,value in control.items())
          and prior["diagnostic_exit"]==2 and prior["cache"]["prior_depth_exact"] is False
          and prior["cache"]["totals_over_ranks"]["prior_mismatches"]==136, "original verdict")
    depth=depth62.audit(owner/"Aobs",a.arm,left)
    check(depth["ok"] is True and not depth["prior_depth_exact"],"unresolved native depth")
    doc=dict(stage="S62",native=NATIVE,prior=PINS,native_depth=depth,prior_exit=2,
             site_hash=digest(orig/"plan.json"),runtime=RUNTIME,free_admission=True,
             sources={name:digest(HOME/name) for name in ("depth62.py","state62.py")},
             claim=False,timing_authorized=False,numerical_gate_passed=False)
    return contexts["Bobs"],doc,a,left


def first_by_layer(a,b,left,right):
    # Report the earliest layer across all four ranks at a matching step.
    # Do not attribute a digest of a batch to any one request.
    for i,(l,r) in enumerate(zip(a.arm["layout"],b.arm["layout"])):
        if l!=r:
            return dict(step=i+1,field="layout")
        pairs=[(x[i],y[i]) for x,y in zip(left["ranks"],right["ranks"],strict=True)]
        if any((x.layout,x.mode,x.depths)!=(y.layout,y.mode,y.depths) for x,y in pairs):
            return dict(step=i+1,field="metadata")
        if all(x.states==y.states for x,y in pairs):
            continue
        for j,(layer,kind) in enumerate(cache41.LAYERS):
            z=slice(j*32,j*32+32)
            ranks=[rank for rank,(x,y) in enumerate(pairs) if x.states[z]!=y.states[z]]
            if ranks:
                return dict(step=i+1,field=kind,layer=layer,ranks=ranks,
                            requests=len(l),query_rows=sum(row[2] for row in l),
                            mode=pairs[0][0].mode,batch_digest=True)
    m,n=len(a.arm["layout"]),len(b.arm["layout"])
    return None if m==n else dict(step=min(m,n)+1,field="length")


def audit(ctx,doc,a,left,owner):
    check(owner==owner.resolve(strict=True) and owner.parent==ctx.scope and
          re.fullmatch(r"tw62-c1b\.[a-zA-Z0-9]{8}",owner.name) and
          (HOME/"start").read_bytes()==f.start(ctx,"Bobs",owner),"owner")
    inventory=HOME/"evidence"
    f.once(inventory,f.inventory(owner))
    f.check_list(owner,inventory,full=True)
    funcs=s.v.receipt_functions()
    b=private(f.observed,expected=s.expected,c=funcs)(ctx,owner,"Bobs")
    check([row["cached"] for row in b.arm["rows"]]==[0]+[16128]*33 and
          sum(step[1] for step in b.arm["steps"])==532480, "APC")
    path=owner/"Bobs"
    stats,_,_,_=funcs.receipts(path/"q38_weave","measure")
    weights=s.v.validate_weights(owner,stats)
    right=cache41.audit(path,b.arm)
    depth=depth62.audit(path,b.arm,right)
    raw=cache41.compare(left,right)
    pair=f.compare(a,b)
    focus=s.profile(a,b)
    first=first_by_layer(a,b,left,right)
    check(bool(first)==bool(raw["differences"]), "cache coverage")
    ok=(depth["ok"] is True and first is None and all(pair["gates"].values())
        and all(row["count"]==0 for row in focus.values()))
    return dict(plan=doc,owner=owner.name,cache=right["summary"],depth=depth,
                coverage=b.info["coverage"],resident=weights,inventory=digest(inventory),
                raw_comparison=raw,first_by_layer=first,comparison=pair,focus=focus,
                diagnostic_exit=0 if ok else 2,formal=False,numerical_gate_passed=False,
                timing_authorized=False,full_state_credit=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("helpers",type=Path)
    parser.add_argument("owner",type=Path,nargs="?")
    args=parser.parse_args()
    check((args.action=="audit")==bool(args.owner), "owner argument")
    ctx,doc,a,left=plan(args.helpers.resolve(strict=True))
    if args.action=="plan":
        print(encoded(doc).decode(),end="")
        return 0
    check((HOME/"plan.json").read_bytes()==encoded(doc),"changed plan")
    if args.action=="run":
        owner=ctx.h.owner_dir()
        check(owner.name.startswith("tw62-c1b."),"lease")
        with (HOME/"start").open("xb") as file:
            file.write(f.start(ctx,"Bobs",owner))
        private(f.base.run,expected=s.expected)(ctx,"Bobs")
        return 0
    result=audit(ctx,doc,a,left,args.owner)
    print(encoded(result).decode(),end="")
    return result["diagnostic_exit"]


if __name__=="__main__":
    sys.exit(main())

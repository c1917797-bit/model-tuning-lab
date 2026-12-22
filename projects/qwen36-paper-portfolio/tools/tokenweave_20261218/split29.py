"""Q32 ordered decomposition at the free F order. Diagnostic only.
P = packed GateUp, C = logical combo, Z = both, A = observation control.
No token injection or mutation of the original installations or evidence.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import open28 as o
from open28 import base, c, check, digest, f, n, private, s, sha, t, z

HERE = Path(__file__).resolve().parent
SOURCES = {"open28.py": "cc9fbcb6cb7dcb201101f61e986869a2f23c8dab0df95e8fa47716e41f4003e0", **o.PINS}
RECEIPTS = {
    "tw28-open.bvBpsSm4": "8708ffaa4a60b562e754ff5b100bf00c65107c918d87c926a0360121df2b2758",
    "tw28-match.5OrVm6Kt": "0cc10e1a36cd298f4c88eb9e09e3778f22256654a211ba8aa9909beae49ac9f4",
    "tw28-repeat.6SLmOLxG": "19e0b897cc78ad3e70f7f69aee1dd96829a335bfee67912a78929569a82890cf"
}
F, R, R2 = RECEIPTS
NATIVE = private(n.NATIVE.expected, __file__=__file__)
COMBO = private(c.expected, __file__=__file__)


def prepare(helpers, side, observer=None):
    check(side in ("A","P","C","Z") and (side!="A" or observer is not None),"arm")
    root = helpers.parent.parent
    for name,pin in SOURCES.items():
        check(digest(HERE/name)==pin,"source drift "+name)
    for name in RECEIPTS:
        private(z.q.sealed, RECEIPTS=RECEIPTS)(root/name)
    native, data = o.replay(helpers,root/F)
    weave, packed = side in ("C","Z"), side in ("P","Z")
    role = "Bobs" if weave else "Aobs"
    ctx = f.setup(helpers,role)
    check(ctx.prompts==native.prompts and ctx.prompt==native.prompt and
          ctx.env_sha==native.env_sha==base.q64.sha_env(ctx.env),"input or env")
    if weave:
        c.bind_prior(ctx,helpers.parent)
    site = ctx.mp.stage.__globals__["HERE"]
    win = s.nat.render(native.keys)
    check(sha(win)==native.rendered["tw_wave.py"],"first appearance order")
    class Files:
        def __truediv__(self,key):
            if key=="tw_wave.py":
                return NS(read_bytes=lambda:win)
            return site/key
    ctx.mp = NS(stage=private(ctx.mp.stage,HERE=Files()))
    ctx.keys = native.keys
    ctx.rendered["tw_wave.py"] = sha(win)
    ctx.binding = dict(native.binding)
    body = (o.render if packed else f.render)(ctx.prompt)
    if observer:
        body = observer.render(body)
    t.attach(ctx,"C" if weave else "A",body)
    ctx.binding.update(variant=side, observer=sha(body), replay_role=role,
                       diagnostic_only=True, pack_applied=packed, weave_applied=weave,
                       extra=digest(Path(observer.__file__)) if observer else None)
    if weave:
        ctx.binding.update(stack=c.STACK,logical_core=c.LEAN)
    fn = COMBO if weave else NATIVE
    return NS(ctx=ctx, native=native, data=data, role=role, side=side, packed=packed,
              weave=weave, expected=fn, observer=observer)


def read_current(job,owner):
    ctx=job.ctx
    check(owner.parent==ctx.scope and owner.name not in RECEIPTS,"fresh owner")
    extra={}
    if job.weave:
        arm,_,direct,missing=private(c.inspect,expected=job.expected)(ctx,owner)
        tw=arm["summary"]["weave"]
        check(tw["first_hit_only"] and tw["core_sha256"]==ctx.prior["core_sha256"]==
              ctx.rendered["tw_lean.py"]==c.LEAN,"C core")
        extra.update(direct=direct,missing=missing,
                     prior_coverage=not missing and direct["unverified_shape_layer_count"]==0)
    else:
        arm=private(n.NATIVE.inspect,expected=job.expected)(ctx,owner)
        extra["prior_coverage"]=True
    check(arm["first"]==arm["dispatched"]==ctx.keys[2:],"order")
    root=owner/job.role
    if job.packed:
        extra["pack"]=z.receipts(root,ctx.rendered["tw_observe.py"])
    else:
        check(not (root/"q38_pack28").exists(),"unplanned pack")
    rows,summary=f.read_trace(ctx,owner,arm)
    check(f.read_sse(root/"client"/n.KEY,s.Q32)[1]==arm["rows"][n.I]["ids"],"independent SSE")
    if job.observer:
        extra["probe"]=job.observer.extract(ctx,owner,arm,rows)
    return arm,rows,extra


def compare(x,y,a,b):
    v=n.comparison(x,y,a,b)
    positions=[j+1 for j,(l,r) in enumerate(zip(a,b)) if (l["hidden"],l["logits"])!=(r["hidden"],r["logits"])]
    return dict(gates=v["gates"], http=v["alignment"]["http"], scan=v["scan"],
                events=v["alignment"]["measured_matches"], first=v["first_fields"],
                changed=positions, target_ids_first=v["first_id"], strict=all(v["gates"].values()))


def audit(job,owner):
    arm,rows,extra=read_current(job,owner)
    _,b,br=job.data
    results={"F":compare(b,arm,br,rows)}
    for key,name in (("R",R),("R2",R2)):
        ref=job.ctx.scope/name
        a=o.native_inspect(job.native,ref)
        ar,_=f.read_trace(job.native,ref,a)
        results[key]=compare(a,arm,ar,rows)
    passed=all(results[k]["strict"] for k in ("R","R2")) and extra["prior_coverage"]
    return dict(arm=job.side,binding=job.ctx.binding,owner=owner.name,extra=extra,
                compared=results,served=arm["summary"],ordered_exact=passed,free=False,
                target="request-20", formal=False,accuracy=False,
                limitations="Only target request has hidden/logit evidence. ND prior does not certify NZ.")


def main(observer=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","run","audit"))
    p.add_argument("side",choices=("A","P","C","Z"))
    p.add_argument("--helpers",type=Path,required=True)
    p.add_argument("--owner",type=Path)
    opt=p.parse_args()
    check(bool(opt.owner)==(opt.action=="audit"),"owner required only for audit")
    job=prepare(opt.helpers.resolve(strict=True),opt.side,observer)
    if opt.action=="run":
        private(base.run,expected=job.expected)(job.ctx,job.role)
        return
    if opt.action=="plan":
        plan,_=job.expected(job.ctx,Path("/plan")/job.role,job.role,1)
        result=dict(side=job.side, role=job.role, plugins=plan["plugin_hashes"],
                    env=plan["plugin_env"],launcher=plan["launcher_sha"],simultaneous=True,
                    binding=job.ctx.binding, free=False, formal=False)
    else:
        result=audit(job,opt.owner.resolve(strict=True))
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if opt.owner and not result["ordered_exact"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()

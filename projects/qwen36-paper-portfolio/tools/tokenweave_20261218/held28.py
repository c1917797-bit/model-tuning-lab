"""Prespecified TP4 independent capture holdout for internal28.C/Z.
Pass the NEW capture service's candidate directory, not the screening capture.
Same CLI as internal28.py. Plan and audit never initialize an accelerator.
"""
import argparse
import json
import os
from pathlib import Path
import re

import internal28 as parent
from internal28 import HERE, check, identity, instantiate, m, z
import capture28 as capture

Proxy = m.replay.Proxy
sha = m.sha
xy, runner = m.xy, m.runner
HOLD = [(18,7),(36,6),(49,23),(56,18)]
SCREEN = [(17,3,7184),(35,2,7200),(48,19,7722),(55,14,7218)]
VARIANTS = {
    "C":"6e22c78dda216fbea4f40a43d12e38dc20f7f26681d119b04cda9680776b1b7a",
    "Z":"846dbccf56b7c0db0e32b716dbc85f4ebee8968a3f674b2ff2bdcdd81645e4f0",
}
PINS = {
    "internal28.py":"89a1e7d8c23508e42b791dc4c00c69d0b051fc01170ef942b40f5dd83cb7bd37",
    "internal28_owner.sh":"116e30e66bbf8d2be726980e3dc12603e5753f24130229ff5b408b3b2ed4561e",
    "gatecost26.py":"9ecc93c75543dcb720f690d924eea5d82e9d8a2e44e786ee0466513543cf3bc5",
    "overlap26.py":"c6a6f3958beebc8cfc0fcf9890c13c169c40a65230d6f0c3ba730de085e0466f",
    "join25.py":"66f9ab7f23d09419e6b848032d93679f2f9e44baea7811176f691306e4d84c14",
    "grid25.py":"5df701cd543307702230f1a75829945cce739114fb3c20b31b7413565e498c36",
    "smooth25.py":"6251398644f310446680f1aef56922726a00bc3d632afcee405b0b9089e5f60a",
}


def selection(raw):
    check(raw["plan_sha"] == identity({k:v for k,v in raw.items() if k!="plan_sha"})
          and raw["plan_sha"]!=xy.base.CAPTURE, "invalid or reused capture")
    frames = raw["frames"]
    check([(f["step"],f["layer"]) for f in frames]==HOLD and
          all(f["native_agrees"] is True and type(f["rows"]) is int and
              7168<=f["rows"]<=8064 and f["rows"]%2==0 for f in frames),"wrong holdout frames")
    digests = [d for f in frames for d in f["metadata"]]
    check(all(len(f["metadata"])==4 for f in frames) and len(set(digests))==16
          and all(re.fullmatch("[a-f0-9]{64}",d) for d in digests),"metadata coverage")
    return [(f["step"],f["layer"],f["rows"]) for f in frames]


def layout_for(geom):
    # xy23's discarded B tries k+384; its tail may be too small on a new M.
    # Only k from A participates in C/Z. Recheck that exact layout exhaustively.
    def layout(flow,n):
        check(n in {v[2] for v in geom},"unknown held-out shape")
        k = xy.tri21_flow.width(n)
        check(k%384==0 and n-2*k>=1536,"small tail")
        rows,inv = flow.permutations(n,k)
        check([rows[j] for j in inv]==list(range(n)),"inverse")
        lost,cross = xy.tri_tree22.compare(n,rows,k)
        check(lost==0,"K64 zone mismatch")
        out = dict(k=k,pieces=[k,k,n-2*k],rows_examined=n,crossing_rows=cross,
                   mismatches=lost,order_sha256=identity([rows,inv]))
        if n-2*(k+384)>=1536:
            original = instantiate(xy.layout,FRAMES=geom)(flow,n)
            check(original["A"]==out,"parent layout drift")
        return {"A":out}
    return layout


def prepare(root,rank=None):
    """Private function globals. No mutation of any pinned module or input."""
    for module in (parent,z,m,m.g,m.j,capture):
        check(Path(module.__file__).resolve()==HERE/(module.__name__+".py"),"library path")
    check(all(sha(HERE/k)==v for k,v in PINS.items()) and
          sha(runner.__file__)=="c6aae005831f7bd4938a523b08b2e5e6657a04cd00bfdda8b7f37e075b184ec2",
          "parent source drift")
    check(z.ARMS==("C","Z") and m.FRAMES==xy.FRAMES==runner.FRAMES==SCREEN and
          m.screen.MIN_MS==0.261 and (m.BURST,m.WARM,m.N)==(6,2,14),"parent contract")
    raw = capture.plan(root,hash_rank=rank)
    geom = selection(raw)
    def verified(path,hash_rank=None):
        check(path==root and hash_rank==rank,"capture identity")
        return raw
    inputs = Proxy(runner.tw_inputs,plan=verified,load=capture.load)
    reference = instantiate(runner.plan,tw_inputs=inputs,FRAMES=geom)
    depth = Proxy(xy.base,plan=instantiate(xy.base.plan,reference_plan=reference,
                                          CAPTURE=raw["plan_sha"]))
    layout = layout_for(geom)
    xplan = instantiate(xy.plan,FRAMES=geom,runner=Proxy(runner,FRAMES=geom),
                        base=depth,layout=layout)
    bound_xy = Proxy(xy,layout=layout,plan=xplan)
    smooth = Proxy(m.screen,plan=instantiate(m.screen.plan,xy=bound_xy))
    join = Proxy(m.j,plan=instantiate(m.j.plan,screen=smooth))
    gate = Proxy(m.g,plan=instantiate(m.g.plan,j=join))
    desc = instantiate(m.describe,FRAMES=geom)
    certify = instantiate(m.certify,describe=desc)
    programs = instantiate(m.programs,describe=desc,certify=certify)
    mix = Proxy(m,programs=programs,plan=instantiate(m.plan,g=gate,programs=programs))
    pair = instantiate(z.programs,m=mix)
    original = instantiate(m.bind,xy=bound_xy,programs=pair)
    tile = Proxy(z,plan=instantiate(z.plan,m=mix,programs=pair),
                 bind=instantiate(z.bind,_original=original))
    cfg,frames = instantiate(parent.plan,z=tile)(root,rank)
    check(cfg["plan_sha"]==raw["plan_sha"] and frames==raw["frames"] and
          cfg["threshold_both_clocks_ms"]==0.261 and cfg["arms"]==["C","Z"] and
          cfg["variants"]==VARIANTS and cfg["variants"]["C"]==cfg["parent_core_sha256"]
          and cfg["allow_internal_format"]
          and cfg["gate"]==dict(wins=7,positive_median_by_order=True,no_regular_peak_growth=True),
          "parent protocol")
    cfg.update(stage="held28",internal28_pin=cfg.pop("pin"),holdout_frames=[list(v) for v in geom],
               screen_capture_sha=xy.base.CAPTURE,independent_capture=True)
    cfg["sources"].update({f:sha(HERE/f) for f in ("held28.py","held28_owner.sh","capture28.py")})
    cfg["pin"]=identity(cfg)
    return cfg,frames,geom,inputs,instantiate(parent.bind,z=tile)


def plan(root,rank=None):
    return prepare(root,rank)[:2]


def session_for(cfg,frames,geom,bind):
    class Session(m.g.Session):
        __iter__=instantiate(m.g.Session.__iter__,FRAMES=geom)
        execute=instantiate(m.g.Session.execute,FRAMES=geom,
                            preflight=instantiate(parent.preflight,bind=bind),
                            measure=instantiate(parent.measure,bind=bind))
    obj=Session.__new__(Session)
    obj.cfg,obj.frames,obj.passed=cfg,frames,0
    return obj


def run(root,out,pin):
    rank=int(os.environ["RANK"])
    cfg,frames,geom,inputs,bind=prepare(root,rank)
    check(cfg["pin"]==pin,"plan changed")
    session=session_for(cfg,frames,geom,bind)
    def configure(path,r):
        check(path==root and r==rank,"worker identity")
        return cfg,session
    instantiate(runner.run,plan=configure,tw_inputs=inputs,
                test_frame=session.execute)(root,out,pin)


def audit(root,out,pin):
    cfg,frames,geom,_,_=prepare(root)
    check(cfg["pin"]==pin,"plan changed")
    def bound(path):
        check(path==root,"audit root")
        return cfg,frames
    report=instantiate(parent.audit,FRAMES=geom,plan=bound)(root,out,pin)
    check(report["exact_chain_checks"]==2272 and len(report["frames"])==4,"holdout coverage")
    passed=report.pop("eligible_for_holdout")
    check(passed=={"Z":all(row["clear"]["Z"] for row in report["frames"])},"holdout decision")
    report.update(holdout_complete=True,holdout_passed=passed,
                  passed_frames=sum(row["clear"]["Z"] for row in report["frames"]))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--out",type=Path)
    p.add_argument("--pin")
    args=p.parse_args()
    if args.out:
        check(args.pin and not args.results,"run requires a frozen plan")
        run(args.candidate,args.out,args.pin)
    else:
        check(bool(args.results)==bool(args.pin),"audit requires a frozen plan")
        obj=audit(args.candidate,args.results,args.pin) if args.results else plan(args.candidate)[0]
        print(json.dumps(obj,sort_keys=True,allow_nan=False))

"""Isolate the full-attention path after norm24's GDN BA mismatch.

The two GDN frames are A/A numerical controls, including checkpoint BA in
logical order. Do not select or report speedups on those two frames. Keep
the exact norm24 candidate for both full-attention frames. All four frames
must pass their bit checks. Only the two changed frames vote on timing.
Plan and audit use norm24.py's arguments. Run via full24_owner.sh only.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import FunctionType

HERE=Path(__file__).resolve().parent
PARENT={"norm24.py":"cb3bba2eeb4937e299e6f8b8ec76298f37f420d357fd3226d78d9e57cea2505e",
        "norm24_owner.sh":"8f2388666148f08ca657343273cf5c3cc35ddb11a9709e7d86e8aa4aefa8cb4c"}
FRAMES=((17,3,7184),(35,2,7200),(48,19,7722),(55,14,7218))
CONTROL={7184,7722}
FULL={7200,7218}


def sealed():
    for f,pin in PARENT.items():
        path=HERE/f
        if not path.is_file() or path.is_symlink() or sha256(path.read_bytes()).hexdigest()!=pin:
            raise RuntimeError("parent drift "+f)


sealed()
import norm24 as n
from norm24 import xy, runner, base, check, sha, identity


def transformed(control,gdn):
    if gdn:
        check(sha(control.__file__)==xy.LEAN,"control drift")
        return control,xy.LEAN
    return n.transformed(control,False)


def describe(rows,control):
    check(rows in FULL|CONTROL and (n.geometry(rows) in n.PINS)==(rows in CONTROL),
          "consumer classification")
    desc=n.describe(rows,control)
    if rows in CONTROL:
        desc.update(candidate_sha256=xy.LEAN,logical_bytes_avoided_per_rank=0)
    check(desc["A"]==desc["B"]==xy.layout(control,rows)["A"] and
          desc["consumer"]==("gdn_ba" if rows in CONTROL else "full_qkv") and
          desc["fields"]==["res2","norm2","q"]+(["ba"] if rows in CONTROL else []) and
          (desc["candidate_sha256"]==xy.LEAN)==(rows in CONTROL),"frame layout")
    return desc


def source():
    # Reuse the sealed six-call protocol, with no B-only operation on GDN.
    raw=(HERE/"norm24.py").read_bytes()
    check(sha256(raw).hexdigest()==PARENT["norm24.py"],"replay drift")
    text=raw.decode()
    body=text[text.index("def test_frame("):text.index("def audit(")]
    for old,new in (
        ('out["ba"] = t.index_select(ba,0,order[1]) if arm=="B" else ba','out["ba"] = ba'),
        ('''            if arm=="B":
                raw = out["norm2"]
                out["norm2"] = (t.index_select(raw,0,order[1]) if gdn else
                                flow.logical_residual(t,raw,stream,order,k))''',
         '''            if arm=="B" and not gdn:
                out["norm2"] = flow.logical_residual(t,out["norm2"],stream,order,k)''')):
        check(body.count(old)==1,"norm24 control anchor")
        body=body.replace(old,new)
    return body


BODY=source()
scope=dict(vars(n),transformed=transformed,describe=describe)
exec(compile(BODY,"<full24.test_frame>","exec"),scope)
test_frame=scope["test_frame"]


def plan(root,rank=None):
    sealed()
    check(Path(n.__file__).resolve()==HERE/"norm24.py" and
          tuple(n.FRAMES)==tuple(runner.FRAMES)==FRAMES and set(n.PINS)=={4,20},
          "frame identity")
    cfg,frames=FunctionType(n.plan.__code__,dict(vars(n),describe=describe))(root,rank)
    check(set(cfg["layouts"])=={str(v) for v in FULL|CONTROL},"layout coverage")
    cfg.update(stage="full_attention_only",gdn_control_rows=sorted(CONTROL),
               full_attention_rows=sorted(FULL),replay_sha256=sha256(BODY.encode()).hexdigest())
    cfg["sources"].update({f:sha(HERE/f) for f in ("full24.py","full24_owner.sh")})
    cfg.pop("pin")
    cfg["pin"]=identity(cfg)
    return cfg,frames


def audit(root,out,pin):
    report=FunctionType(n.audit.__code__,dict(vars(n),plan=plan))(root,out,pin)
    check((report["exact_output_checks"],report["ba_reconstruction_checks"])==(2240,320)
          and tuple((r["step"],r["layer"],r["rows"]) for r in report["frames"])==FRAMES,
          "audit coverage")
    changed=[]
    for row in report["frames"]:
        is_control=row["rows"] in CONTROL
        row["unchanged_control"]=is_control
        if is_control:
            row["candidate_for_holdout"]=False
        else:
            changed.append(row)
    check({r["rows"] for r in changed}==FULL,"full frame coverage")
    report["full_candidate_for_holdout"]=all(r["candidate_for_holdout"] for r in changed)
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
        runner.plan=plan
        runner.test_frame=test_frame
        runner.run(args.candidate,args.out,args.pin)
    else:
        check(bool(args.results)==bool(args.pin),"audit requires a frozen plan")
        obj=audit(args.candidate,args.results,args.pin) if args.results else plan(args.candidate)[0]
        print(json.dumps(obj,sort_keys=True,allow_nan=False))

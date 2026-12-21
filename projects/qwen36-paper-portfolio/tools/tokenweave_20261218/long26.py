"""Diagnostic Q64 extension of join25 C, with all guard23 fallbacks.

Place beside cross26.py, guard23_deploy.py and guard23_coverage.py in
D/tw22paper, outside both service directories. The parent is the sealed
tw23guard64 child of tw22stack64. Only tw_lean.py and the manifest change.

  long26.py {build,check} GUARDED_PARENT NEW_DEPLOY
  long26.py proof GUARDED_PARENT NEW_DEPLOY --owner VERIFY_OWNER
  long26.py projection OWNER Q64_REPORT > PROJECTION
  NEW_DEPLOY/vtc22_audit.py OWNER PROJECTION > VTC
  long26.py coverage OWNER Q64_REPORT VTC [--layout HISTORICAL_LAYOUT]

Continue to run stack64_budget22.py for verify and its independent audit.
Do not reuse the previous variant's verification. A separate q64_live.py
measure needs its own complete audited C verify owner. These supplemental
checks grant neither performance nor model-level numerical acceptance.
"""
import argparse
import json
from pathlib import Path
from types import FunctionType

import cross26
import guard23_deploy as guard
import guard23_coverage as review
from gdn21_deploy import MANIFEST, read_source, sha
from vtc22_coverage import require

HERE=Path(__file__).resolve().parent
PARENT="8730495af68be76e51d25af45156876e48ef7587d58e8193782782c2860b644c"
TRANSFORM="99a524a6c7cf01f137bb2ba617be533c22659b000c6024139a22df4fceb185c1"
LEAN="edaae217daf4f2200a3e02653603c16b3034d642415daeab34ab099aa2df2e2a"
COVERAGE="55e64567fa92ecc1f9e47a70047b34a85b82310203b87f85300829c44e354d16"
SITE={**guard.SITE,"tw_lean.py":LEAN}
for mod,pin in (
    (cross26,TRANSFORM),(review,COVERAGE),
    (guard,"4cd4588e27d18a825c09f70294412fa6655220fc2565a23e4f073bf1d1b45c28"),
    (guard.base,"8499627788b8d20b2759ce38784e0cb9b4263b943a1a68f2f21e76696aa237c0"),
):
    path=Path(mod.__file__).resolve()
    require(path.parent==HERE,"source outside helper directory")
    read_source(path,pin,lf=True)
require(guard.SITE==review.SITE and guard.SITE["tw_lean.py"]==cross26.PARENT_LEAN
        and LEAN!=cross26.PARENT_LEAN,"guarded parent ABI")


def render(parent):
    parent=Path(parent)
    require(parent.is_dir() and not parent.is_symlink(),"guarded parent directory")
    doc=json.loads(read_source(parent/MANIFEST,PARENT))
    files={k:read_source(parent/k,v) for k,v in doc["files"].items()}
    require(doc["guard23_parent"]==guard.PARENT and doc["guard23_layout"]==guard.LAYOUT
            and doc["stack22_parent"]==guard.base.Q32
            and doc["guard23_shapes"]==[list(x) for x in sorted(guard.ALLOWED)]
            and doc["measure_host_depth"]==2 and doc["measure_buffers"]==doc["verify_buffers"]==6,
            "wrong guard, graph or queue")
    for marker in (b"cache[n]=flow.indices(",b"k=((n+576)//1152)*384",b"import tw_lean as flow"):
        require(files["tw_live.py"].count(marker)==1,"selector contract")
    files["tw_lean.py"]=cross26.projection(files["tw_lean.py"])
    pins={k:sha(v) for k,v in files.items()}
    require({k for k in pins if pins[k]!=doc["files"][k]}=={"tw_lean.py"}
            and all(pins[k]==v for k,v in {**guard.base.Q64,**SITE,
                    "vtc22_audit.py":guard.AUDIT}.items()),"unexpected Q64 change")
    doc.update(scope="Q64 guarded VTC and join25 C diagnostic",long26_parent=PARENT,
               cross26_transform=TRANSFORM,route26="contiguous",ba_order="logical",
               long26_generator=sha(read_source(Path(__file__),lf=True)),files=pins)
    files[MANIFEST]=(json.dumps(doc,sort_keys=True,indent=2)+"\n").encode()
    return files


# Preserve exclusive creation, manifest-last order, byte-level reopening,
# and the original Q64 baseline, graph, five-file site and proof contracts.
deploy=FunctionType(guard.base.deploy.__code__,dict(guard.base.deploy.__globals__,render=render))
_proof=review.bind(guard.proof,SITE=SITE)


def proof(owner,output,doc):
    require(doc["long26_parent"]==PARENT and doc["cross26_transform"]==TRANSFORM
            and doc["ba_order"]=="logical" and doc["route26"]=="contiguous"
            and sha(read_source(output/MANIFEST))==doc["manifest_sha256"],"wrong proof variant")
    return _proof(owner,output,doc)


# No mutation of the historical checker. Only the current projection hash
# changes. Its VTC checker and the frozen prior retain their separate pins.
_project=review.bind(review.q64.projection_worker,SITE=SITE)
reopen=review.bind(review.q64.reopen,SITE=SITE,projection_worker=_project)
receipt=review.bind(review.q64.receipt,SITE=SITE,reopen=reopen)
projection=review.bind(review.q64.projection,receipt=receipt)
_review=review.bind(review.inspect,SITE=SITE,receipt=receipt,reopen=reopen)


def coverage(owner,report,direct,layout=review.LAYOUT):
    result=_review(owner,report,direct,layout)
    projected=result["projection"]
    require(result["source_sha256"]==COVERAGE and projected["pins"]==SITE
            and projected["eligible_steps"]>0 and result["guard_allowed_shapes"]==sorted(guard.ALLOWED)
            and not result["numerical_credit_for_fallback"],"guard coverage drift")
    verify=result["mode"]=="verify"
    steps=projected["eligible_steps"] if verify else 1
    require(projected["structural_hits_per_rank"]==steps*63 and
            projected["actual_input_checks"]==projected["boundary_checks"]==
            (steps*189*4 if verify else 0),"logical projection coverage")
    result.update(source_sha256=sha(read_source(Path(__file__),lf=True)),
                  guard_source_sha256=COVERAGE,long26_parent=PARENT,
                  route26="contiguous",ba_order="logical",merge_instrumented=False,
                  selector_eligible_steps_per_rank=steps,formal_performance=False,
                  numerical_gate_passed=False)
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    for name in ("build","check","proof"):
        p=sub.add_parser(name)
        p.add_argument("parent",type=Path)
        p.add_argument("output",type=Path)
        if name=="proof":
            p.add_argument("--owner",type=Path,required=True)
    for name in ("projection","coverage"):
        p=sub.add_parser(name)
        p.add_argument("owner",type=Path)
        p.add_argument("report",type=Path)
        if name=="coverage":
            p.add_argument("vtc",type=Path)
            p.add_argument("--layout",type=Path,default=review.LAYOUT)
    args=cli.parse_args()
    if args.action=="projection":
        result=projection(args.owner,args.report)
    elif args.action=="coverage":
        result=coverage(args.owner,args.report,args.vtc,args.layout)
    else:
        result=deploy(args.parent,args.output,args.action=="build")
        if args.action=="proof":
            result=proof(args.owner,args.output,result)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if result.get("prior_shape_coverage_complete") is False:
        raise SystemExit(2)


if __name__=="__main__":
    main()

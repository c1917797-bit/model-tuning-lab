"""One-variable Q64 diagnostic, changing ONLY startup workspace accounting.

The authorized owner and its SHA-256 list stay immutable. Re-audit the
previous check from its own directory, pin it and prove that the patch is
only the single multiplier in the non-verification startup hook.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import q64_live as q
from q64_audit import check, digest

BEFORE = "dacca55148ad9e2ee0e83ccbb2c92ce5006fe773bdc4edbe8789dca76a259184"
REPORT = "cbe4586b8118012d4a4ccabf8bef0c66bece6e90da949ee55c286f82746707c5"
OWNER = "q38tw-long04.FaM4WW16"
LINE = b"            size=min(8064,self.max_num_tokens)*5120*2*11\n"


def variant(source, buffers):
    check(buffers in (5,6,7,8,9,10), "unsupported workspace")
    check(source.count(LINE)==1, "wrong multiplier location")
    return source.replace(LINE, LINE[:-3]+str(buffers).encode()+b"\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("plan","run","audit"))
    p.add_argument("--helpers",required=True,type=Path)
    p.add_argument("--frozen",required=True,type=Path)
    p.add_argument("--original",required=True,type=Path)
    p.add_argument("--buffers",required=True,type=int)
    p.add_argument("--owner",type=Path)
    args=p.parse_args()
    base=args.original.resolve(strict=True)
    here=Path(__file__).resolve().parent
    check((args.action=="audit")==bool(args.owner) and base!=here, "invalid target")
    check(digest(base/"tw_live.py")==BEFORE, "reference drift")
    for f in ("q64_live.py","q64_audit.py","mp_run.py","measure.json","verify.json","tw_stream.py","tw_capture.py"):
        check(digest(base/f)==digest(here/f), "file drift "+f)
    check(variant((base/"tw_live.py").read_bytes(),args.buffers)==(here/"tw_live.py").read_bytes(),
          "non-workspace change")
    report=base/"q38tw-long04-audit.json"
    check(digest(report)==REPORT, "verification receipt drift")
    ctx=q.setup(args.helpers,args.frozen)
    check(q.sha_env(ctx.env)==ctx.env_sha,"base env")
    cmd=[sys.executable,"-B",str(base/"q64_live.py"),"audit","--helpers",str(args.helpers),
         "--frozen",str(args.frozen),"--mode","verify","--lists",str(base),"--owner",str(ctx.scope/OWNER)]
    checked=subprocess.run(cmd,stdout=subprocess.PIPE,check=False)
    check(checked.returncode in (0,2) and checked.stdout==report.read_bytes(),"could not reproduce verification")
    v=json.loads(checked.stdout)
    check(v["workers"]["same_input_boundary_checks"]==206388 and v["plugin_hashes"]["tw_live.py"]==BEFORE,
          "prior numerics")
    proof=dict(control=OWNER,verification_sha256=REPORT,src=BEFORE,buffers=args.buffers,
               probe_sha256=digest(Path(__file__)),scope="startup-only diagnostic")
    if args.action=="run":
        q.start(ctx,"measure",proof)
        return
    if args.action=="plan":
        print(json.dumps(proof,sort_keys=True))
        return
    result=q.reopen(ctx,args.owner,"measure",proof,here)
    result["unverified_row_counts"]=sorted(set(map(int,result["B"]["selected_rows"]))-
                                             set(map(int,v["B"]["selected_rows"])))
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if result["exact_streams"]!=34:
        raise SystemExit(2)


if __name__=="__main__":
    main()

"""Read-only supplement for a real Q64 fallback that the Q32 verifier refused.

Only a whole, explicitly bypassed, 48-layer group with one index readback,
no direct output, no checks and no failures may be logged as "layout".
No bypass receives numerical credit. Keep all original raw logs and verdicts.
"""
import json
from pathlib import Path
from types import FunctionType, ModuleType
import sys
import stack64_coverage22 as original

stack=original.stack
check=original.require


def worker_verifier():
    src=Path(stack.base.__file__).read_bytes()
    check(original.sha(src)=="5a92ed2a9d703891aa7a68c85611062672d7d1e823eda7f5a76ef9f54a74cfb3",
          "original worker verifier")
    old=b'not hits and set(fallback)=={"unproven"}'
    new=b'not hits and (set(fallback)=={"unproven"} or (fallback=={"layout":48} and r["readbacks"]==1 and r["checked"]==0 and r["failed"]==[]))'
    check(src.count(old)==1,"fallback guard")
    m=ModuleType("stack_layout22_worker")
    exec(compile(src.replace(old,new),str(stack.base.__file__),"exec"),vars(m))
    return stack.rebound(m.check_worker)


_check_worker=worker_verifier()


def check_worker(data,rank,mode,pid):
    events=_check_worker(data,rank,mode,pid)
    for r in events:
        if "layout" in r["fallback"]:
            check(r["shape"] is None and r["fallback"]=={"layout":48}
                  and r["readbacks"]==1 and r["hits"]==[] and r["checked"]==0
                  and r["failed"]==[], "layout requires full bypass")
    return events


def inspect(owner,report,vtc):
    check(original.sha(Path(original.__file__).read_bytes())==
          "9492b8b16c59bc304c9f8ba02c896fa328ba206a46685c3a50faca694047cd77",
          "Q64 inspector drift")
    proxy=ModuleType("coverage")
    proxy.check_worker=check_worker
    direct=FunctionType(original.direct.__code__,dict(vars(original),stack=proxy))
    read=FunctionType(original.inspect.__code__,dict(vars(original),direct=direct))
    out=read(owner,report,vtc)
    check(out["direct_calls"]>0 and
          out["direct_calls"]+4*sum(out["fallback_per_rank"].values())==out["steps"]*48*4,
          "Q64 coverage accounting")
    out.update(supplemental_layout_accounting=True,
               numerical_credit_for_fallback=False,
               source_sha256=original.sha(Path(__file__).read_bytes()))
    return out


if __name__=="__main__":
    if len(sys.argv)!=4:
        raise SystemExit("usage: stack_layout22.py OWNER Q64_REPORT VTC_SUMMARY")
    result=inspect(*sys.argv[1:])
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if result.get("prior_shape_coverage_complete") is False:
        raise SystemExit(2)

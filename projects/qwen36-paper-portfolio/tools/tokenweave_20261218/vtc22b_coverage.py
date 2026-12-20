"""Audit live-index VTC22 using the original independent Q32 checks.

Engine alignment, shape proof, admission rules, four-rank reconciliation and
the rejection of zero direct writes are inherited without changing the source.
"""
from hashlib import sha256
from pathlib import Path
from types import FunctionType
import json
import sys
import vtc22_coverage as base

if sha256(Path(base.__file__).read_bytes()).hexdigest() != "5a92ed2a9d703891aa7a68c85611062672d7d1e823eda7f5a76ef9f54a74cfb3":
    raise ValueError("coverage helper changed")
SITE=dict(base.SITE)
SITE.update({"vtc22.py":"6a26567806c2e38f15f535ffdf678994b64a988ab3fc19041cc6742a7d20dc43", "tw_live.py":"1f81fd600b269c5facfc208c42c4016051d8a5f61638eea91859806b3d60babb"})
REASONS=base.REASONS|{"capture","no_builder","stale","layout"}


def rebound(fn,**bindings):
    return FunctionType(fn.__code__,dict(vars(base),SITE=SITE,REASONS=REASONS,**bindings),fn.__name__)


check_worker=rebound(base.check_worker)
inspect=rebound(base.inspect,check_worker=check_worker)


if __name__=="__main__":
    if len(sys.argv)!=4:
        raise SystemExit("usage: vtc22b_coverage.py OWNER PROJECTION_JSON VTC22_AUDIT_JSON")
    print(json.dumps(inspect(*sys.argv[1:]),sort_keys=True,allow_nan=False))

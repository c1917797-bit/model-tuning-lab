"""Audit ALT residuals plus live-index VTC22 using the original independent Q32 checks.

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
SITE.update({"vtc22.py":"6a26567806c2e38f15f535ffdf678994b64a988ab3fc19041cc6742a7d20dc43", "tw_live.py":"624564fae96513708fa07ebf835788212a913e8119220a21ce8ec56fd242d705",
             "tw_lean.py":"bb5a966e8f73514189bb654124d3f8f33653ac382bca25b27009bd9e0a8b258d"})
REASONS=base.REASONS|{"capture","no_builder","stale","layout"}


def rebound(fn,**bindings):
    return FunctionType(fn.__code__,dict(vars(base),SITE=SITE,REASONS=REASONS,**bindings),fn.__name__)


check_worker=rebound(base.check_worker)
inspect=rebound(base.inspect,check_worker=check_worker)


if __name__=="__main__":
    if len(sys.argv)!=4:
        raise SystemExit("usage: stack22_coverage.py OWNER PROJECTION_JSON VTC22_AUDIT_JSON")
    print(json.dumps(inspect(*sys.argv[1:]),sort_keys=True,allow_nan=False))

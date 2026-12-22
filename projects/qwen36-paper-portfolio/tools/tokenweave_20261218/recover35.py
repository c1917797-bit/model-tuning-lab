"""Read the original Q64 run and comparison, adapting the transport exactly once.

The 32K-to-64K adapter is a one-shot operation. Both observer contexts start
from the same frozen, verified baseline and render their own stage. The two
services, results, deployments, and owners remain distinct.
"""
from copy import copy
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import cycle35 as c
from cycle35 import z,check,private,digest

OWNER="tw29-cyclec35.oAACa8MF"
SOURCE="667b99be6d2ff5e56d5d83f097e35c4b9eeaf2bf0ab3b472f731497c9555681b"
MANIFEST="559c1ef81d0c9e3b3d663c6fc9ee74056252de2e01494a197d444be16ca642f3"
LISTING="6f542bc4f6229a4960781ac945142ec5d0bff2f796572a430cf4a36d3c325df6"
PLAN="2a7d7e852666eb57c5f0667a2ba02daf41ad91effc35c7db50ed1d29ed035548"


def contexts(h):
    wd=h.parent/"tw19wd"
    owner=h.parent.parent/OWNER
    check(c.HERE==wd and digest(wd/"cycle35.py")==SOURCE
          and digest(wd/"tw29-cyclec35-plan.json")==PLAN
          and digest(wd/(OWNER+".evidence"))==LISTING
          and digest(owner/"SHA256SUMS")==MANIFEST
          and (owner/"exit_code").read_text().strip()=="0","original run")
    c.verify()
    f=h.parent/"natural-q64.QArrOr70/private/frozen.json"
    baseline=z.base.setup(h,z.LENGTH,f)
    def snapshot(site,length,frozen):
        check((site,length,frozen)==(h,65536,f) and baseline.length==length,
              "transport parameters")
        ctx=copy(baseline)
        ctx.env=dict(baseline.env)
        ctx.prompts=copy(baseline.prompts)
        return ctx
    base=SimpleNamespace(setup=snapshot,q64=z.base.q64)
    local=SimpleNamespace(**dict(vars(z),setup=private(z.setup,base=base)))
    ctx,receipts,ctrl,source=private(c.prepare,z=local)(h)
    check(source==f,"input")
    return local,ctx,receipts,ctrl,source,owner


def recover(h):
    local,ctx,receipts,ctrl,f,owner=contexts(h)
    return private(c.audit,z=local)(h,ctx,receipts,owner,ctrl,f)


if __name__=="__main__":
    report=recover(Path(sys.argv[1]).resolve()/"pressure02")
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    if not (report["free_ids_exact"] and report["coverage"]):
        raise SystemExit(2)

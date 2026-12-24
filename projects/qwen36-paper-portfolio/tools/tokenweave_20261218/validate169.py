"""On yyp, test evidence routing with closed MAIN jobs. Never start a service."""
from pathlib import Path
import json
import os
import sys
import time
from unittest.mock import patch

import lease169 as lease
import run162 as r
import validate162
from q64_audit import check, closed


def validate(d,n,k,folder,out):
    t=r.score.context(d,k)
    archive=t.d.parent
    old,_=lease.bound(archive,archive)
    current,meta=lease.bound(archive,n)
    now=(time.clock_gettime(time.CLOCK_BOOTTIME),time.time(),
         Path("/proc/sys/kernel/random/boot_id").read_text().strip(),os.getuid())
    check(lease.remaining(current,*now)>0,"no active renewal")
    try:
        lease.remaining(old,*now)
    except ValueError as err:
        check(str(err)=="expired","unexpected previous state")
    else:
        raise ValueError("old window still active")
    actual=[]
    for arm in "ab":
        owner,=n.glob(("tw151-c" if k==32 else "tw142-s")+"015"+arm+".*")
        closed(owner)
        check(lease.closed(t,owner)==meta,"unlinked owner")
        check(not owner.name.startswith("tw-q"),"task data is never a performance arm")
        actual.append(owner.name)
    plan=r.stage.bound(t,folder)
    check(all(s["key"].startswith(f"q{k}-") for s in plan["slots"]),"slot")
    with patch.object(t.h,"start",side_effect=AssertionError("service requested")):
        report=validate162.dry(t,folder,out)
    check(len(report["arms"])==6 and not report["measured"] and report["formal_pairs"]==0,"dry")
    return dict(profile=k,window=meta,prior_expired=True,quality_owner_checks=actual,
                original_inputs_checked=len(t.prompts),dry=report,approved=False,formal=False)


if __name__=="__main__":
    d,n,k,folder,out=sys.argv[1:]
    print(json.dumps(validate(Path(d),Path(n),int(k),Path(folder),Path(out)),
                     sort_keys=True,allow_nan=False))

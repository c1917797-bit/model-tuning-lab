"""Materialize the authorized successor window on yyp, without editing its predecessor."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

START="2026-12-26T09:03:02+00:00"
STOP="2026-12-28T09:03:02+00:00"
PREVIOUS="b68cf49939a203cf0f90c377cb241ba7402f17e578cedc6824d6ca3748c1f01c"
CLOCK_CHECK="""python3 - "$base/window.json" <<'WINDOW195'
import json,os,sys,time
from pathlib import Path
from datetime import datetime
w=json.loads(Path(sys.argv[1]).read_text())
now=time.time()
boot=time.clock_gettime(time.CLOCK_BOOTTIME)
if not (w["uid"]==os.getuid() and w["boot_id"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        and datetime.fromisoformat(w["utc_start"]).timestamp()<=now<datetime.fromisoformat(w["utc_stop"]).timestamp()
        and w["boottime_start_seconds"]<=boot<w["boottime_stop_seconds"]):
    raise SystemExit("outside renewed window")
WINDOW195
"""


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,v):
    with p.open("x") as f:
        print(json.dumps(v,sort_keys=True,allow_nan=False),file=f)


def create(old,root):
    if old.parent!=root.parent or not root.name.startswith("continuation-48h-20261226T090302Z.") or digest(old/"launch.sha256")!=PREVIOUS:
        raise ValueError("unexpected predecessor or destination")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=old,check=True)
    w=json.loads((old/"window.json").read_text())
    if not (w["utc_stop"]==START and w["target"]=="yyp/ma" and w["uid"]==os.getuid()==2101
            and w["boot_id"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            and w["physical_npu"]==[2,3,4,5] and w["logical_npu"]==[0,1,2,3]):
        raise ValueError("scope")
    now=time.time()
    boot=time.clock_gettime(time.CLOCK_BOOTTIME)
    start=datetime.fromisoformat(START).timestamp()
    stop=datetime.fromisoformat(STOP).timestamp()
    lower=max(w["boottime_stop_seconds"],boot+start-now)
    upper=boot+stop-now
    if not 172790<upper-lower<=172800.01:
        raise ValueError("clock skew")
    w.update(utc_start=START,utc_stop=STOP,boottime_start_seconds=lower,
             boottime_stop_seconds=min(upper,lower+172800),boottime_created_seconds=boot,
             previous_window=digest(old/"window.json"),
             authorization="User renewed physical 2-5 for 48 h from the prior expiry on 2026-12-25. MAIN shared rotation, release after each arm.",
             scope="Paper MMLU and independent token-consistency diagnosis. Preserve external jobs.")
    write(root/"window.json",w)
    cfg=json.loads((old/"YYP_LEASE_CONFIG.json").read_text())
    for name in ("tp4_owner","single_owner","window"):
        ref=cfg[name]
        src=Path(ref["path"])
        if src.parent!=old or digest(src)!=ref["sha256"]:
            raise ValueError(name)
        dst=root/src.name
        if name!="window":
            script=src.read_text()
            if script.count("out=\"$(mktemp")!=1:
                raise ValueError("owner format")
            with dst.open("x") as f:
                f.write(script.replace('out="$(mktemp',CLOCK_CHECK+'out="$(mktemp'))
            dst.chmod(0o700)
            sp.run(["bash","-n",str(dst)],check=True)
        cfg[name]=dict(path=str(dst),bytes=dst.stat().st_size,sha256=digest(dst))
    write(root/"YYP_LEASE_CONFIG.json",cfg)
    for k in ("32","64"):
        (root/k).mkdir(mode=0o700)
        shutil.copyfile(old/k/"catalog.json",root/k/"catalog.json")
    print(json.dumps(dict(window=digest(root/"window.json"),config=digest(root/"YYP_LEASE_CONFIG.json"),
                          start=START,stop=STOP,duration=w["boottime_stop_seconds"]-lower)))


if __name__=="__main__":
    os.umask(0o077)
    create(Path(sys.argv[1]).resolve(strict=True),Path(__file__).resolve().parent)

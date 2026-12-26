"""Separate MAIN lease for E2E work. Same group lock, physical 2..5 and per-stage release."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

START="2026-12-26T10:24:24+00:00"
STOP="2026-12-28T10:24:24+00:00"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,v):
    with p.open("x") as f:
        print(json.dumps(v,sort_keys=True,allow_nan=False),file=f)


def create(old,root):
    if old.parent!=root.parent or not root.name.startswith("e2e-48h-20261226T102424Z.") or digest(old/"launch.sha256")!="50660578925dd7bb0dd57a2175ea005831ff6eeee92d0f7c98d9e822a0563826":
        raise ValueError("unexpected source or destination")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=old,check=True)
    w=json.loads((old/"window.json").read_text())
    if not (w["target"]=="yyp/ma" and w["uid"]==os.getuid()==2101
            and w["boot_id"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            and w["physical_npu"]==[2,3,4,5] and w["logical_npu"]==[0,1,2,3]):
        raise ValueError("scope")
    now=time.time()
    boot=time.clock_gettime(time.CLOCK_BOOTTIME)
    start=datetime.fromisoformat(START).timestamp()
    stop=datetime.fromisoformat(STOP).timestamp()
    if not start<=now<stop or stop-start!=172800:
        raise ValueError("clock")
    w.update(utc_start=START,utc_stop=STOP,boottime_start_seconds=boot+start-now,
             boottime_stop_seconds=boot+stop-now,boottime_created_seconds=boot,
             previous_window=digest(old/"window.json"),
             authorization="User requested continued 48 h E2E work on 2026-12-26. MAIN shared, per-stage release.",
             scope="Weave E2E, quality, numerical and throughput verification. MMLU first. Preserve external jobs.")
    write(root/"window.json",w)
    cfg=json.loads((old/"YYP_LEASE_CONFIG.json").read_text())
    for name in ("tp4_owner","single_owner","window"):
        ref=cfg[name]
        src=Path(ref["path"])
        if src.parent!=old or digest(src)!=ref["sha256"]:
            raise ValueError(name)
        dst=root/src.name
        if name!="window":
            with dst.open("xb") as f:
                f.write(src.read_bytes())
            dst.chmod(0o700)
            sp.run(["bash","-n",str(dst)],check=True)
        cfg[name]=dict(path=str(dst),bytes=dst.stat().st_size,sha256=digest(dst))
    write(root/"YYP_LEASE_CONFIG.json",cfg)
    print(json.dumps(dict(window=digest(root/"window.json"),config=digest(root/"YYP_LEASE_CONFIG.json"),
                          start=START,stop=STOP,duration=stop-start)))


if __name__=="__main__":
    os.umask(0o077)
    create(Path(sys.argv[1]).resolve(strict=True),Path(__file__).resolve().parent)

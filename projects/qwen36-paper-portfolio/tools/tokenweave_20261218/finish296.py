"""Run one independent CPU-only S290 final review after its own successful close."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

import review290 as review

HOME = Path(__file__).resolve().parent
BOOT = "c8932133-701b-41a3-85ff-80c7036e788c"
STOP = "2026-12-28T09:03:02+00:00"
KEY = "519a19caf3f96807f1344f98f80635af8c38d17eb0090ae518f22baf73a3951c"


def put(name, value):
    with (HOME/name).open("x", encoding="utf-8") as handle:
        print(json.dumps(value, sort_keys=True, allow_nan=False), file=handle)


def ticks(pid):
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])


def status(failed, done, live):
    if failed:
        raise ValueError("S290 failed, retain partial evidence")
    if done:
        return True
    if not live:
        raise ValueError("controller gone without terminal")
    return False


def main(pin):
    d = HOME.parent/review.JOB
    prefix = HOME.parent/"tw290-review.BUfY5rug/prefix3.json"
    ident = json.loads((d/"identity.json").read_bytes())
    review.require(HOME.name.startswith("tw296-review.") and HOME.parent == d.parent and
                   Path.cwd().name == "tw142-queue.utN3uESI" and review.digest(prefix) == KEY and
                   review.digest(HOME/"launch.sha256") == pin and
                   (ident["pid"], ident["ticks"], ident["launch"], ident["stop"]) ==
                   (3692029,747093475,review.PIN,STOP) and os.getuid() == 2101)
    sp.run(["sha256sum","--quiet","-c","launch.sha256"], cwd=HOME, check=True)
    job = dict(folder=HOME.name, pid=os.getpid(), ticks=ticks(os.getpid()), boot=BOOT, launch=pin,
               source=review.PIN, stop=STOP, formal=False, cpu_only=True)
    with (HOME.parent/"tw296-claim.json").open("x") as f:
        print(json.dumps(job, sort_keys=True), file=f)
    put("identity.json", job)
    try:
        until = datetime.fromisoformat(STOP).timestamp()
        while True:
            review.require(Path("/proc/sys/kernel/random/boot_id").read_text().strip() == BOOT and
                           (d/"identity.json").read_bytes() == (d.parent/"tw290-claim.json").read_bytes())
            try:
                same = ticks(ident["pid"]) == ident["ticks"]
            except FileNotFoundError:
                same = False
            if status((d/"failure.json").exists(), (d/"terminal.json").exists(), same):
                break
            review.require(time.time() < until)
            time.sleep(20)
        remaining = int(until-time.time())
        review.require(remaining > 0)
        data = sp.check_output([sys.executable,"-B",str(HOME/"review290.py"),str(d),"13"],
                               timeout=min(remaining,1800))
        result = json.loads(data)
        review.require(result["receipts"][:3] == json.loads(prefix.read_bytes())["receipts"] and
                       len(result["receipts"]) == 13 and all(x["full"] for x in result["paired"].values()))
        put("all.json", result)
        review.require((HOME/"all.json").read_bytes() == data)
        put("terminal.json", dict(quality=result["paired"], digest=review.digest(HOME/"all.json"),
                                  mmlu=False, formal=False))
    except BaseException as exc:
        put("failure.json", dict(error=str(exc)[:240]))
        raise


if __name__ == "__main__":
    os.umask(0o077)
    main(sys.argv[1])

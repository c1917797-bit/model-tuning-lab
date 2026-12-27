"""Recover stopped S252 waiter against the real S251 claim. Run on stdin in S252."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

import serial252 as s
from measure252 import HERE, q, check, read, save, digest, guard, PROOF, PROG, CLAIM


PIN = "0b7342403f0f157fd4031127bcf41576d94c74ecbdb554a7f30d3a1792db4fab"
RECOVERY = q.E/"tw253-follow-claim.json"


def running(record):
    try:
        data = Path(f"/proc/{record['pid']}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return False
    return int(data[19]) == record["ticks"] and data[0] != "Z"


def main():
    window = guard(PIN)
    q.live(window)
    old = read(s.PENDING)
    prior = read(q.E/"tw251-claim.json")
    check(old["launch"] == PIN and old["job"] == HERE.name and not running(old)
          and "ValueError: witness stopped" in (HERE/"follow.log").read_text()
          and not CLAIM.exists() and not PROOF.exists() and not (HERE/"queue.log").exists(),
          "original waiter or measurement")
    check(prior["job"] == s.PREVIOUS.name and prior["launch"] == s.PRE_PIN
          and prior == read(s.PREVIOUS/"identity.json") and prior["plan"]["key"] == "ctrl251-64"
          and prior["plan"]["pool"] == 892 and digest(s.PREVIOUS/"launch.sha256") == s.PRE_PIN,
          "numerical witness")
    me = dict(pid=os.getpid(), ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
              job=HERE.name, launch=PIN, until=window["utc_stop"], witness=digest(s.PREVIOUS/"identity.json"))
    save(RECOVERY, me)
    print(json.dumps(me), flush=True)
    term = s.PREVIOUS/"terminal.json"
    end = time.monotonic()+3600
    while not term.exists():
        q.live(window)
        check(time.monotonic()<end and not (s.PREVIOUS/"failure.json").exists()
              and (running(prior) or term.is_file()), "no active witness")
        time.sleep(8)
    check(read(term) == dict(formal=False, lossless=False, exact=True, result=digest(s.PREVIOUS/"result.json"))
          and digest(s.PREVIOUS/"identity.json") == me["witness"], "incomplete witness")
    guard(PIN)
    q.live(window)
    sp.run([sys.executable, "-B", "qualify252.py", PIN], cwd=HERE, check=True)
    stamp = digest(PROOF)
    sp.run([*PROG, "check", PIN, stamp], cwd=HERE, check=True)
    check(read(RECOVERY) == me and not CLAIM.exists(), "duplicate")
    q.live(window)
    with (HERE/"queue.log").open("x") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        os.execv(sys.executable, [*PROG, "collect", PIN, stamp])


if __name__ == "__main__":
    os.umask(0o077)
    main()

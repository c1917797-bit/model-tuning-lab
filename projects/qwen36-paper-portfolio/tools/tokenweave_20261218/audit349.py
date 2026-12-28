"""Verify the sealed ordinary install and independent native services off-device.

Run on yyp in the evidence directory via python3.11 -B - < .../audit349.py.
Never acquire MAIN, spawn a server, change capacity or rewrite any receipt.
"""
import json
from pathlib import Path
import re
import subprocess as sp
import sys

import control345 as c

PIN = "b3de0b06c5a29b4808b2c27dd579f59a8ab574b23e0762316f2495de9ab9665b"
HOLD = "2e1ae17d9a549fe7d1176f85d83716e2d54382560b66bea4676bf9a0f3eb6236"
check, read, digest = c.check, c.read, c.digest


def protocol(spec, key):
    k,pool = c.CASES[key]
    args = spec["argv"]
    check(spec["source"] == c.S342 and spec["arm"] == "native" and spec["formal"] is False
          and spec["pool"] == pool and spec["launch"] == PIN, "entry")
    if key == "ctrl345-kv64":
        check(args[-2:] == [c.n.OPTION,"892"], "expected constrained control")
        args = args[:-2]
    else:
        check(spec["automatic_pool"], "automatic pool")
    check(c.n.OPTION not in args, "unexpected override")
    return [c.profile(args,k),spec["order_hash"],spec["common"],spec["base_env"],spec["plugins"]]


def observe(key, path, previous):
    k,blocks = c.CASES[key]
    obj = read(path)
    owner = c.q.owner(key)
    root = owner/"native"
    check(obj["owner"] == owner.name and obj["blocks"] == blocks and not obj["formal"] and
          not obj["free_lossless"] and not obj["state_equivalence"] and
          digest(owner/"SHA256SUMS") == obj["manifest"], "audit metadata")
    sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],check=True,cwd=owner)
    raw = sp.check_output([*c.PROG,"audit",PIN,str(k),key],cwd=c.HERE,timeout=420)
    check(raw == path.read_bytes(), "independent audit")
    entry = read(root/"ENTRY_PLAN.json")
    spec = protocol(entry,key)
    if blocks == 892:
        log = "\n".join((root/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
        seen = re.findall(r"Overriding num_gpu_blocks=(\d+) with num_gpu_blocks_override=(\d+)",log)
        check(set(seen) == {("924","892")}, "override origin")
    diff = obj["unexplained"]
    unseen = {x["key"] for x in previous["vs_A1"]["changes"] if x["source"]=="unseen"}
    left = {x["key"] for x in diff}
    check(len(left) == len(diff) == 32-obj["three"]["release_vs_control"], "distinct requests")
    first = min((x["native"]["step"] for x in diff),default=None)
    return spec, dict(owner=owner.name,blocks=blocks,report=digest(path),manifest=obj["manifest"],
                      start=(owner/"started_target_clock").read_text().strip(),
                      end=(owner/"ended_target_clock").read_text().strip(),
                      enqueued=obj["order"]["verified_native_enqueues"],three=obj["three"],
                      first_different_frame=obj["comparison"]["first_geometry_delta"],
                      first_different_id_step_in_install=first,previously_unseen=len(unseen),
                      unseen_reproduced=len(unseen-left),remaining=sorted(left))


def audit():
    c.fixed(PIN)
    folder = c.HERE
    hold = c.q.E/"tw343-hold.jyDOpUqV/summary.json"
    check(folder.name == "tw202-pairs.control345.CdwaXkUV" and digest(hold)==HOLD and
          read(c.CLAIM)==read(folder/"identity.json") and read(c.CLAIM)["launch"]==PIN and
          not (folder/"failure.json").exists(), "identity")
    summary = read(hold)
    term = read(folder/"terminal.json")
    reports = term["reports"]
    keys = ["ctrl345-q64","ctrl345-q32"]
    if c.need_aligned(read(folder/"ctrl345-q64.json")["three"]):
        keys.append("ctrl345-kv64")
    check(set(keys)==set(reports) and not term["formal"] and not term["free_lossless"], "closure")
    specs,results = {},{}
    for key in keys:
        src = folder/(key+".json")
        k = c.CASES[key][0]
        check(digest(src)==reports[key], "report")
        specs[key],results[key] = observe(key,src,summary["profiles"][str(k)])
    if len(keys) == 3:
        check(specs[keys[0]] == specs[keys[2]], "native parameters")
    else:
        check(not list(c.q.E.glob("tw-ctrl345-kv64.*")), "unexpected control")
    check(len({x["owner"] for x in results.values()})==len(keys), "distinct services")
    return dict(job=folder.name,launch=PIN,source=c.S342,holdout=HOLD,terminal=digest(folder/"terminal.json"),
                results=results,formal=False,free_lossless=False,worker_state_proven=False)


if __name__ == "__main__":
    print(json.dumps(audit(),sort_keys=True,allow_nan=False))

"""S290. Complete new Q64 C1 release checks against existing native arms.
Use S209's original payloads, native seals, smoke, and exact response review.
The revised measurement wheel changes natural Q64 cache capacity.
"""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch

import serial209 as old
import trial264 as release
from serial209 import q, r, host, HERE, need

PARENT = HERE.parent/"tw209-serial.TRU5Lrmx"
OLD = "ef553f7137db66527c986a39e869dc516ebb7a143ebc3e8cd546e5ff3fc1e2df"
SERIES = HERE.parent/"tw264-release.I8CVvndZ"
PIN = "b01ea31ddaa10d72477fe8bbe876417a7531cbeba5d3e35349b4e9b914884af9"
MEASURE = "d78642aaf1488b5c743158d87a9aace89eb0d11422f002e02c8b97dca9729583"
CLAIM = HERE.parent/"tw290-claim.json"
PROG = [q.PREFIX, "-B", str(HERE/"serial290.py")]
ORDER = (11, 12, *range(11))
ENTRY = old.entry


def tag(k, i):
    need(k == 64 and i in ORDER, "arm")
    return f"tw290-q64-{i:03d}b-"+HERE.name.split(".")[-1].lower()


def entry(t, data, k, root, port, key):
    plan, env = ENTRY(t, data, k, root, port, key)
    need(env["VLLM_PLUGINS"] == t.h.BASE+",q38_weave" and
         env["PYTHONPATH"] == str(release.RELEASE/"site") and
         plan["wheel"] == release.WHEEL and plan["concurrency"] == 1 and
         "--num-gpu-blocks-override" not in plan["argv"], "candidate conditions")
    plan.update(stage="S290-unified-021-Q64-serial")
    return plan, env


def validate(record, binding, i):
    proof = record["proof"]
    count = {10:39, 12:36}.get(i, 128)
    need(record["binding"] == binding and binding["profile"] == 64 and binding["index"] == i and
         binding["task"] == ("HumanEval" if i >= 11 else "GSM8K") and
         binding["wheel"] == release.WHEEL and binding["count"] == record["exact"] == count and
         record["same_answers_reuse_frozen_verdict"] is True and not record["formal"] and
         0 <= record["correct"] <= count and count <= record["tokens"] <= 2048*count and
         record["owner"].startswith(tag(64, i)+".") and proof["mixed_events"] == proof["direct_calls"] == 0
         and proof["resident"] == 692 and len(set(proof["pids"])) == len(proof["guard"]) == 4 and
         proof["cache_tokens"] == 735281, "serial check")


def bind(stack, pin):
    need(HERE.name.startswith("tw290-release.") and HERE.parent == host.NEW and HERE == release.HERE and
         q is release.q and old.u is release.u and old.s is release.s and Path.cwd() == r.HOME[64], "scope")
    for d, key in [(HERE, pin), (PARENT, OLD), (SERIES, PIN)]:
        q.checked(d, key)
    for d, names in [(PARENT, ["serial209.py"]), (SERIES, ["trial264.py", "receipt264.py",
                                                           "trial211.py", "trial212.py"])]:
        for name in names:
            need((HERE/name).read_bytes() == (d/name).read_bytes(), "parent code")
    q.pin(release.RELEASE/"report64.json", MEASURE)
    timing = q.read(release.RELEASE/"report64.json")
    need(timing["formal"] and timing["wheel"] == release.WHEEL and
         timing["timing"]["median_gain_pct"] >= 10 and len(timing["pairs"]) == 3 and
         q.read(release.RELEASE/"terminal.json") == dict(report=MEASURE, timing_only=True) and
         q.read(PARENT/"terminal.json") == dict(formal=False, reason="serial-collected-review-required") and
         q.read(SERIES/"terminal.json") == dict(completed=[17,116], formal=False, lossless=False), "qualification")


def child(stack, act, pin, i):
    bundle = old.setup(stack, 64)
    for obj, attr, fn in [(old.u, "SITE", release.RELEASE/"site"), (old.u, "WHEEL", release.WHEEL),
                          (old.u, "installed", release.installed), (old.s, "measure", release.workers),
                          (old, "entry", entry), (old, "tag", tag)]:
        stack.enter_context(patch.object(obj, attr, fn))
    info, binding = old.qualify(bundle, 64, i, pin)
    prev = q.read(PARENT/"bindings64.json")[i]
    need(prev["plugins"] != binding["plugins"] and prev["wheel"] != binding["wheel"] and
         dict(prev, plugins=binding["plugins"], wheel=binding["wheel"]) == binding, "original A binding")
    r.bound(bundle)
    if act == "check":
        print(json.dumps(binding, sort_keys=True))
        return
    need(q.read(CLAIM) == q.read(HERE/"identity.json") and q.read(CLAIM)["launch"] == pin and
         binding == q.read(HERE/f"binding-{i}.json"), "launch plan")
    data = info[0]
    t = bundle[0]
    if act == "run":
        for obj, attr, fn in [(old.u, "entry", entry), (old.u, "tag", lambda k:tag(k, i)),
                              (old.u, "BUDGET", old.BUDGET),
                              (old.batch, "collect", lambda *a:old.collect(*a, info[2]))]:
            stack.enter_context(patch.object(obj, attr, fn))
        return old.u.serve(t, data, 64, pin)
    need(act == "audit", "mode")
    row = old.audit(t, data, 64, info, binding, pin)
    validate(row, binding, i)
    print(json.dumps(row, sort_keys=True, allow_nan=False))


def stage(pin, i):
    label = tag(64, i)
    old.ready()
    binding = json.loads(sp.check_output([*PROG, "check", pin, str(i)], timeout=520))
    q.save(HERE/f"binding-{i}.json", binding)
    q.log("bound", tag=label, task=binding["task"], count=binding["count"])
    while True:
        old.ready()
        need(not list(r.N.glob(label+".*")), "existing arm")
        if (r.CONTROL/"tp4.json").exists():
            time.sleep(6)
            continue
        info = sp.check_output(["npu-smi", "info"], text=True, timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s", info)) != list("2345"):
            time.sleep(6)
            continue
        q.checked(HERE, pin)
        cmd = [q.PREFIX, "-B", str(q.ADMIT), "--config", str(r.CFG), "--wait-seconds", "60",
               "tp4", label, "--", "timeout", "-k", "95s", str(old.BUDGET+170)+"s",
               *PROG, "run", pin, str(i)]
        q.log("main", tag=label)
        with (HERE/f"run-{i}.log").open("a") as sink:
            ret = sp.run(cmd, stdout=sink, stderr=sp.STDOUT)
        owners = list(r.N.glob(label+".*"))
        if ret.returncode == 75 and not owners:
            time.sleep(8)
            continue
        need(ret.returncode == 0 and len(owners) == 1 and q.read(owners[0]/"exit_code") == 0, "MAIN")
        break
    q.log("released", owner=owners[0].name)
    raw = sp.check_output([*PROG, "audit", pin, str(i)], timeout=520)
    rec = json.loads(raw)
    validate(rec, binding, i)
    path = HERE/f"audit-{i}.json"
    q.save(path, rec)
    q.log("paired", task=binding["task"], index=i, exact=rec["exact"], correct=rec["correct"],
          tokens=rec["tokens"], digest=sha256(path.read_bytes()).hexdigest())


def main(act, pin, i):
    with ExitStack() as stack:
        bind(stack, pin)
        need(i in ORDER, "index")
        if act != "watch":
            need(act in ("check", "run", "audit"), "mode")
            return child(stack, act, pin, i)
        host.bind(stack, old.PREV, 64)
        old.ready()
        need(i == ORDER[0] and not CLAIM.exists() and not list(r.N.glob("tw290-q*")), "duplicate")
        ident = dict(folder=HERE.name, pid=os.getpid(), launch=pin, stop=host.STOP, formal=False,
                     ticks=int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]),
                     order=list(ORDER), wheel=release.WHEEL, eligibility=MEASURE)
        q.save(CLAIM, ident)
        q.save(HERE/"identity.json", ident)
        completed = []
        try:
            for j in ORDER:
                stage(pin, j)
                completed.append(j)
                if j != ORDER[-1]:
                    time.sleep(45)
            q.save(HERE/"terminal.json", dict(completed=completed, formal=False, review_required=True))
        except BaseException as e:
            q.save(HERE/"failure.json", dict(completed=completed, error=str(e)[:240]))
            raise


if __name__ == "__main__":
    os.umask(0o077)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))

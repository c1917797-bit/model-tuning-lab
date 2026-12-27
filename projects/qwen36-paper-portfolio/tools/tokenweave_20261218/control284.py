"""S252 native controls. Only prompt digests determine enqueue order.
No candidate response is passed to the server. Never rescore a timing pair.
"""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time
from unittest.mock import patch

import control248 as c
from control248 import n, q, read, save, digest, check, tag, changes, response179

HERE = Path(__file__).resolve().parent
B = q.E/"tw202-pairs.m252.ktQkzmg5"
BPIN = "0b7342403f0f157fd4031127bcf41576d94c74ecbdb554a7f30d3a1792db4fab"
REPORT = "d78642aaf1488b5c743158d87a9aace89eb0d11422f002e02c8b97dca9729583"
CLAIM = q.E/"tw284-claim.json"
PROG = [sys.executable, "-B", str(HERE/"control284.py")]
ROUNDS = {"ctrl284-r2": 2, "ctrl284-r1": 1, "ctrl284-r3": 3}


def fixed(pin):
    check(HERE == q.HERE == n.HERE == Path.cwd() and HERE.name.startswith("tw202-pairs.control284."),
          "scope")
    window = q.guard(pin)
    for folder, binding in [(c.X, c.PARENT), (B, BPIN)]:
        check(folder.resolve(strict=True) == folder and digest(folder/"launch.sha256") == binding,
              "source binding")
        sp.run(["sha256sum", "--quiet", "-c", "launch.sha256"], cwd=folder, check=True)
    check(digest(c.X/"report64.json") == c.REPORT and digest(B/"report64.json") == REPORT and
          read(B/"terminal.json") == dict(report=REPORT, timing_only=True) and
          not (B/"failure.json").exists() and read(B/"identity.json") == read(q.E/"tw252-claim.json"),
          "source closure")
    return window


def pair(key):
    i = ROUNDS[key]
    score = read(B/"report64.json")
    a, b = score["pairs"][i-1]
    packet = B/f"q64-r{i}-b.json"
    check(a == read(c.X/"report64.json")["pairs"][i-1][0] and b == read(packet)["row"] and
          a["arm"] == "A" and b["arm"] == "B" and a["round"] == b["round"] == i and
          a["wheel"] is None and b["wheel"] == c.WHEEL and b["direct_calls"] > 0 and
          b["resident_roundtrips"] == 692 and a["peak_http"] == b["peak_http"] == 32 and
          a["inputs"] == b["inputs"] and a["argv"] == b["argv"] and a["protocol"] == b["protocol"],
          "source identity")
    streams = []
    for row, name, arm in [(a, f"q64-r{i}-a", "native"), (b, f"m252-q64-r{i}-b", "candidate")]:
        owner = q.owner(name)
        root = owner/arm
        check(owner.name == row["owner"] and q.runner.tree(root) == row["tree"] and
              c.CAPACITY(root, 64) == c.POOL and row["eligible"] and not row["diagnostic"], "sealed")
        streams.append(n.order174.packets(root, 64, row["receipt"]))
    old, free = streams
    delta = changes(old, free)
    check(delta["matched"] == score["free_schedule"][i-1]["measured_exact"], "free agreement")
    t = n.score.context(q.D, 64)
    t.unified = True
    plan = q.runner.client.qualification(t, q.PLAN, q.Q/"proof64.json", q.PROOFS[64])
    ordered = n.layout(t.h.KEYS, list(map(n.tw_wave.content, t.prompts)), free["order"])
    base, _ = n.score.historical(t, "A")
    src = digest(packet), ordered, c.POOL, free, dict(native=base["owner"])
    return t, plan, old, src, delta


def child(act, pin, key):
    t, plan, old, src, delta = pair(key)
    _, stamp = n.lease.bound(t.d.parent, q.E)
    pre = dict(key=key, launch=pin, source=src[0], order=tag(src[1]), pool=c.POOL,
               automatic_pool=True, formal=False, report=REPORT, matched=delta["matched"])
    if act == "check":
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)/"native"
            root.mkdir()
            spec, _ = c.natural_entry(t, plan, root, 12345, pin, stamp, src, True)
            check(spec["order_hash"] == pre["order"] and spec["source"] == src[0], "preflight")
        print(json.dumps(pre, sort_keys=True))
        return
    check(read(HERE/"identity.json") == read(CLAIM) and read(CLAIM)["plans"][key] == pre, "controller")
    with patch.object(n, "entry", c.natural_entry), patch.object(n, "capacity", c.natural_pool), \
         patch.object(n, "label", lambda k: "tw-"+key), patch.dict(n.diag.LIMIT, {64: 1530}):
        if act == "run":
            # The serving helper requires a five-slot tuple. Only its first three fields are used.
            return n.serve(t, plan, pin, stamp, (*src[:3], None, None))
        check(act == "audit", "action")
        result = n.audit(t, plan, pin, stamp, src)
    root = q.owner(key)/"native"
    check(root.parent.name == result["owner"] and c.CAPACITY(root, 64) == c.POOL, "C identity")
    info = result["order"]
    check(info["verified_native_enqueues"] == 34 and info["all_queued_in_dispatch_order"] and
          info["complete_single_wave"] and info["measured_waves"] == [32], "real native enqueues")
    replay = n.order174.packets(root, 64, result["client"])
    cmp = response179.compare(old, src[3], replay)
    check(cmp["native_vs_release"] == delta["matched"] and
          cmp["release_vs_control"] == result["comparison"]["matched"] and
          cmp["same_geometry"] == result["same_frames"] and
          (cmp["same_packet_widths"] == 32) == result["same_packet_widths"], "three-way check")
    def focus(v):
        return next((z for z in v["changes"] if z["key"] == "request-17"), None)
    bc = changes(src[3], replay)
    r17 = dict(a_b=focus(delta), a_c=focus(changes(old, replay)), b_c=focus(bc))
    print(json.dumps(dict(result, plan=pre, three=cmp, request17=r17, unexplained=bc["changes"],
                          lossless=False, accepted=False), sort_keys=True, allow_nan=False))


def main(act, pin, *args):
    window = fixed(pin)
    if act != "collect":
        check(act in ("check", "run", "audit") and len(args) == 2 and
              args[0] == "64" and args[1] in ROUNDS, "command")
        return child(act, pin, args[1])
    check(not args and not CLAIM.exists() and not any(list(q.E.glob("tw-"+k+".*")) for k in ROUNDS)
          and not any((HERE/f).exists() for f in ("identity.json", "terminal.json", "failure.json")),
          "duplicate")
    q.live(window)
    sp.run([sys.executable, "-B", "measure252.py", "audit", BPIN], cwd=B, check=True, timeout=600)
    plans = {k: json.loads(sp.check_output([*PROG, "check", pin, "64", k], cwd=HERE, timeout=420))
             for k in ROUNDS}
    check(len({x["order"] for x in plans.values()}) == 3, "unique layouts")
    ident = dict(job=HERE.name, pid=os.getpid(),
                 ticks=int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]),
                 launch=pin, until=window["utc_stop"], plans=plans, formal=False)
    save(CLAIM, ident)
    save(HERE/"identity.json", ident)
    try:
        q.PROGRAM = PROG
        previous = q.handoff()
        results = {}
        for key in ROUNDS:
            previous = q.take(pin, window, 64, key, previous)
            obj = json.loads(sp.check_output([*PROG, "audit", pin, "64", key], cwd=HERE, timeout=500))
            path = HERE/(key+".json")
            save(path, obj)
            results[key] = digest(path)
            q.log("audited", key=key, three=obj["three"])
            if not obj["three"]["response_control_exact"]:
                break
            if len(results) < 3:
                time.sleep(20)
        save(HERE/"terminal.json", dict(formal=False, lossless=False, results=results))
    except BaseException as e:
        save(HERE/"failure.json", dict(error=str(e)[:250]))
        raise


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])

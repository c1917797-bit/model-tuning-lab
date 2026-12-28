"""Run one prefix-aware B trial on the exact S264 endpoint and original A.
Predeclared focus: second HTTP batch of shard 116. No timing or quality promotion.
"""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import trial264 as prior
from trial264 import q, r, HERE, host, PREV, need, geometry
import arrival221
import hops226
import hops287
import tail289

BASE = HERE.parent/"tw264-release.I8CVvndZ"
PIN = "b01ea31ddaa10d72477fe8bbe876417a7531cbeba5d3e35349b4e9b914884af9"
FAIL = "2d7d1b893bc5203e1d7c0f000337298894b29997d2efd69a0ceb2980a00caa3e"
REF = HERE.parent/"tw289-path.FygjE7Xz"
REFPIN = "a1463e024035a6747498289c3ccf198fb5a0081bc8a76565261e394ae8cefde1"
PROG = [q.PREFIX, "-B", str(HERE/"control292.py")]
CLAIM = HERE.parent/"tw292-claim.json"
ENTRY, REPORT = prior.entry, prior.report


def name(k, i):
    need(k == 64 and i == 116, "case")
    return "tw292-q64-116-"+HERE.name.split(".")[-1].lower()


def entry(t, data, k, root, port, key):
    spec, env = ENTRY(t, data, k, root, port, key)
    extra = dict(VLLM_PLUGINS=env["VLLM_PLUGINS"]+",q226_probe,q292_hot",
                 PYTHONPATH=str(HERE/"site")+os.pathsep+env["PYTHONPATH"],
                 Q226_TRACE=str(root/"arrival.jsonl"))
    env.update(extra)
    spec["plugin_env"].update(extra)
    spec.update(stage="S292-short-prefix-first-step", diagnostic_only=True, receiver_pin=key)
    return spec, env


def review(result, baseline, observed):
    a = result["versus_AB"][0]
    prev = baseline["versus_AB"][0]
    need(prev["frozen_lost"] == [14719] and prev["exact"] == 356 and
         prev["prefill"][1] == [1,29,2] and baseline["prefill"][1] == [1,16,15] and
         a["prefill"] == prev["prefill"] and result["reference"] == baseline["reference"]
         and result["wheel"] == baseline["wheel"] == prior.WHEEL and
         result["profile"] == 64 and result["index"] == 116 and
         result["proof"]["cache_tokens"] == baseline["proof"]["cache_tokens"] == 735281 and
         result["proof"]["resident"] == 692 and result["correct"][:2] == [24,23], "parent")
    old, new = set(prev["different"]), set(a["different"])
    need(len(new) == 384-a["exact"] and 14719 in old, "complete comparison")
    success = (observed[1]["active"] and not new and not a["frozen_lost"] and
               result["step_exact"][0] and result["correct"][-1] == result["correct"][0])
    return dict(predeclared=14719, active=observed[1]["active"], target_exact=14719 not in new,
                recovered_vs_264=len(old-new), introduced_vs_264=len(new-old),
                original_losses_recovered=sorted(set(prev["frozen_lost"])-set(a["frozen_lost"])),
                new_losses=sorted(set(a["frozen_lost"])-set(prev["frozen_lost"])),
                packet=result["prefill"][1], all_frames_equal=result["step_exact"][0],
                shard_witness=success, accepted=False)


def report(*args):
    capture = StringIO()
    with redirect_stdout(capture):
        REPORT(*args)
    result = json.loads(capture.getvalue())
    path = r.N/result["owner"]/"candidate"
    rows = list(map(json.loads, (path/"arrival.jsonl").read_bytes().splitlines()))
    sizes = [len(q.read(p/"REQUEST.json")["prompt"]) for p in sorted(path.glob("batch-*"))]
    need(sizes == [32]*12, "packet sizes")
    summary = arrival221.summarize(rows, sizes, geometry(path))
    segments = hops226.inspect(path, summary)
    out = hops287.inspect(path, dict(segments=segments))
    who = q.read(path/"direct.json")
    first = hops287.decode((path/"socket.bin").read_bytes())[0]
    need(who == dict(pid=first[1], tid=first[2], blocking=True, sockets=1), "receiver")
    hits, empty, native = tail289.ROW.unpack((path/"tail.bin").read_bytes())
    need(hits+native >= out["tags"] and native >= empty, "phase coverage")
    raw = (path/"hot.jsonl").read_bytes()
    hot = list(map(json.loads, raw.splitlines()))
    steps = [x["step"] for x in rows for _ in x["arrivals"]]
    need(len(hot) in (12,13) and [x["step"] for x in hot[:12]] == steps[:384:32] and
         {x["pid"] for x in hot} == {who["pid"]} and
         all(not x["active"] or (x["solo"] and x["seen"] and x["eligible"] and
             not x["aborted"] and x["block"] > 0 and p["first_intake"] == 1)
             for x,p in zip(hot[:12], summary["packets"], strict=True)), "phase binding")
    decision = review(result, q.read(BASE/"result116.json"), hot)
    print(json.dumps(dict(result, decision=decision, receiver=out, segments=segments, summary=summary,
                          direct=who, tail=dict(hits=hits, empty=empty, native=native),
                          hot=hot, trace292=prior.sha256(raw).hexdigest()), sort_keys=True, allow_nan=False))


def main(act, pin, i):
    need(HERE.name.startswith("tw292-path.") and HERE.parent == host.NEW and i == 116, "scope")
    q.checked(HERE, pin)
    q.pin(BASE/"result116.json", FAIL)
    for folder, key in [(REF, REFPIN), (BASE, PIN)]:
        q.checked(folder, key)
        for line in (folder/"launch.sha256").read_text().splitlines():
            digest, f = line.split()
            q.pin(HERE/f, digest)
    need((HERE/"hot292.py").read_bytes() == (HERE/"site/q292_hot.py").read_bytes() and
         q.read(BASE/"terminal.json") == dict(completed=[17,116], formal=False, lossless=False), "base")
    with ExitStack() as stack:
        host.bind(stack, PREV, 64)
        for attr, value in [("entry", entry), ("report", report), ("name", name), ("CLAIM", CLAIM),
                            ("PROG", PROG), ("STAGES", (116,))]:
            stack.enter_context(patch.object(prior, attr, value))
        if act != "watch":
            need(act in ("check", "run", "audit"), "mode")
            if act != "check":
                need(q.read(CLAIM) == q.read(HERE/"identity.json") and q.read(CLAIM)["launch"] == pin,
                     "claim")
            return prior.child(stack, act, pin, i)
        prior.ready()
        need(not CLAIM.exists() and not list(r.N.glob("tw292-q64-*")), "duplicate")
        ident = dict(folder=HERE.name, pid=os.getpid(), launch=pin, stop=host.STOP, formal=False,
                     ticks=int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]))
        q.save(CLAIM, ident)
        q.save(HERE/"identity.json", ident)
        try:
            res = prior.run_stage(pin, i)
            q.save(HERE/"terminal.json", dict(formal=False, lossless=False, decision=res["decision"]))
        except BaseException as e:
            q.save(HERE/"failure.json", dict(error=str(e)[:240]))
            raise


if __name__ == "__main__":
    os.umask(0o077)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))

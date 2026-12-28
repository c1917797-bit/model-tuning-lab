"""Cross-profile check of the short-prefix policy. S295 is diagnostic only."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch

import control292 as parent
from control292 import host, q, r, need, HERE, prior, PREV, geometry, hops226, hops287, arrival221

SOURCE = HERE.parent/"tw292-path.thDbRFFs"
PIN = "ca3db6d5af980758b5519288b3328d40c5dd64b98d76849290aae97b088ddd5a"
REVIEW = HERE.parent/"tw294-review.cv8MQZxI/output.json"
OUT = "d954aca92c5372dc1637a06b7a8b76d40e169d419d3cd5bb989718bce06cd956"
LABEL = "tw295-q32-116-"+HERE.name.split(".")[-1].lower()
CLAIM = HERE.parent/"tw295-claim.json"
PROG = [q.PREFIX, "-B", str(HERE/"control295.py")]
STATE = HERE.parent.parent/"e2e-48h-20261226T102424Z.2xVT5rEr/tw202-pairs.state291.6q39HQtL"
SERIAL = HERE.parent/"tw290-release.gS7K3GKi"
BATCH = prior.batch


def entry(t, data, k, root, port, key):
    spec, env = prior.OLD(t, data, k, root, port, key)
    need(k == 32 and env["VLLM_PLUGINS"] == t.h.BASE+",q38_weave" and
         env["Q38_WEAVE_MODE"] == "measure" and env["PYTHONPATH"] == str(prior.RELEASE/"site") and
         spec["wheel"] == prior.WHEEL and "--num-gpu-blocks-override" not in spec["argv"] and
         not spec["profiling"], "official launch")
    extra = dict(VLLM_PLUGINS=env["VLLM_PLUGINS"]+",q226_probe,q292_hot,q295_phase",
                 PYTHONPATH=str(HERE/"site")+os.pathsep+env["PYTHONPATH"],
                 Q226_TRACE=str(root/"arrival.jsonl"))
    env.update(extra)
    spec["plugin_env"].update(extra)
    spec.update(stage="S295-short-prefix-Q32", family="q38_weave-0.2.1",
                diagnostic_only=True, receiver_pin=key, full_complete=False)
    return spec, env


def workers(path, k, hashes):
    proof = prior.receipt264.workers(path, k, hashes, "measure")
    text = (path/"server.stdout").read_text(errors="replace")
    need(k == 32 and proof["resident"] == 0 and not (path/"q38_resident38").exists() and
         "weave-post-guard" not in text and "Overriding num_gpu_blocks" not in text, "Q32 path")
    return proof


def phases(trace, extra, hot, pid):
    steps = [x["step"] for x in trace for _ in x["arrivals"]]
    need(len(steps) in (384,385) and len(steps[:384:32]) == len(set(steps[:384:32])) == 12,
         "packet intake")
    # The unscored retirement request can be pending during shutdown.
    measured = set(steps[:384])
    controls = set(steps[384:])
    tags = {row["step"]:row for row in hot}
    audit = {row["step"]:row for row in extra}
    need(len(tags) == len(hot) and len(audit) == len(extra) and
         measured.issubset(audit) and set(tags).issubset(audit) and
         all(step > max(measured) for step in (audit.keys()-measured)) and
         len(audit.keys()-measured) <= 1 and (not controls or controls.issubset(audit)), "step coverage")
    for step, event in audit.items():
        flag = tags.get(step)
        need(event["pid"] == pid and event["status"] == "ok" and type(event["active"]) is bool and
             event["adds"] == (steps.count(step) if step in measured else 1) and
             event["tagged"] is (flag is not None) and
             event["active"] is bool(flag and flag["active"]), "phase receipt")
        if flag:
            need(flag["pid"] == pid and (not flag["active"] or
                 (event["adds"] == 1 and flag["block"] == 896 and flag["seen"] and flag["solo"] and
                  flag["eligible"] and not flag["aborted"])), "hot evidence")
    return [audit[k] for k in steps[:384:32]]


def report(*args):
    capture = StringIO()
    with redirect_stdout(capture):
        parent.REPORT(*args)
    result = json.loads(capture.getvalue())
    root = r.N/result["owner"]/"candidate"
    need(result["profile"] == 32 and result["reference"] == prior.prior.ORDER[32,116] and
         result["wheel"] == prior.WHEEL and result["correct"][:2] == [24,23], "case")
    def lines(name):
        return list(map(json.loads, (root/name).read_bytes().splitlines()))
    rows = lines("arrival.jsonl")
    sizes = [len(q.read(p/"REQUEST.json")["prompt"]) for p in sorted(root.glob("batch-*"))]
    need(sizes == [32]*12, "packet sizes")
    summary = arrival221.summarize(rows, sizes, geometry(root))
    segments = hops226.inspect(root, summary)
    receiver = hops287.inspect(root, dict(segments=segments))
    who = q.read(root/"direct.json")
    first = hops287.decode((root/"socket.bin").read_bytes())[0]
    need(who == dict(pid=first[1], tid=first[2], blocking=True, sockets=1), "receiver")
    hits, empty, native = parent.tail289.ROW.unpack((root/"tail.bin").read_bytes())
    need(hits+native >= receiver["tags"] and native >= empty, "sockets")
    starts = phases(rows, lines("phase295.jsonl"), lines("hot.jsonl"), who["pid"])
    original = r.N/"tw180-q32-116a.bdKggqIJ"/"native"
    pairs = []
    for path in sorted(root.glob("batch-*")):
        old = original/path.name
        need((old/"REQUEST.json").read_bytes() == (path/"REQUEST.json").read_bytes(), "request drift")
        def stream(folder):
            x = sorted(q.read(folder/"RESPONSE.json")["choices"], key=lambda y:y["index"])
            need([e["index"] for e in x] == list(range(32)), "batch")
            return [(e["token_ids"], e["text"], e["finish_reason"], e.get("stop_reason")) for e in x]
        pairs.extend(zip(stream(old), stream(path), strict=True))
    a = result["versus_AB"][0]
    same = sum(x == y for x,y in pairs)
    need(len(pairs) == 384 and a["exact"] == sum(x[0] == y[0] for x,y in pairs)
         and summary["packets"][1]["first"] == 14699 and a["prefill"][1] == [1,29,2], "responses")
    decision = dict(active=starts[1]["active"], target_exact=pairs[52][0] == pairs[52][1], same=same,
                    ids=a["exact"], frozen_lost=a["frozen_lost"], geometry=result["step_exact"][0],
                    witness=starts[1]["active"] and same == 384 and not a["frozen_lost"] and
                    result["correct"][2] == 24 and result["step_exact"][0], accepted=False)
    hashes = {f:prior.sha256((root/f).read_bytes()).hexdigest() for f in
              ("phase295.jsonl", "hot.jsonl", "direct.json", "tail.bin", "socket.bin")}
    print(json.dumps(dict(result, decision=decision, phases=starts, hashes=hashes, summary=summary,
                          segments=segments, receiver=receiver, direct=who), sort_keys=True, allow_nan=False))


def child(stack, act, pin):
    part = prior.prior.prior(32,116)
    t, data = BATCH.setup(stack, 32, 116)
    plan = BATCH.preview(t, data)
    old, _ = prior.OLD(t, data, 32, Path("/plan/candidate"), 1, host.KEY)
    u = prior.u
    plan.update(plugins=old["plugin_hashes"], wheel=u.WHEEL, release=host.KEY, mode="measure")
    need(plan == q.read(part/"plan.json") and len(list(BATCH.groups(data))) == 12, "historical A")
    for obj, attr, fn in [(u,"SITE",prior.RELEASE/"site"), (u,"WHEEL",prior.WHEEL),
                          (u,"installed",prior.installed), (u,"entry",entry), (u,"tag",lambda _:LABEL),
                          (u,"BUDGET",BATCH.TIMEOUT), (prior.s.audit173.ranks173,"workers",workers),
                          (prior,"name",lambda k,i:LABEL)]:
        stack.enter_context(patch.object(obj, attr, fn))
    new, _ = entry(t, data, 32, Path("/plan/candidate"), 1, pin)
    need(plan["argv"] == data[2].C.digest(new["argv"]) and plan["environment"] == new["base_env_sha"] and
         plan["generation"] == new["generation"] and new["common_window"] == host.W and
         new["plugin_hashes"] != plan["plugins"] and new["wheel"] != plan["wheel"], "conditions")
    if act == "check":
        print(LABEL, int(r.active()), prior.WHEEL)
    elif act == "run":
        u.serve(t, data, 32, pin)
    else:
        need(act == "audit", "mode")
        report(t, data, 32, 116, pin, part)


def watch(pin):
    q.log("waiting", tag=LABEL)
    while True:
        prior.ready()
        need(not list(r.N.glob(LABEL+".*")), "owner")
        # Let both S291 arms and the first S290 GSM8K stage through; never take a lock here.
        pending = [p for p in (STATE, SERIAL) if not (p/"failure.json").exists()
                   and not (p/"terminal.json").exists()]
        if ((STATE in pending and not list(STATE.parent.glob("tw-state291-b.*"))) or
                (SERIAL in pending and not list(r.N.glob("tw290-q64-000b-*"))) or
                (r.CONTROL/"tp4.json").exists()):
            time.sleep(6)
            continue
        info = sp.check_output(["npu-smi","info"], text=True, timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s", info)) != list("2345"):
            time.sleep(5)
            continue
        q.checked(HERE, pin)
        cmd = [q.PREFIX, "-B", str(q.ADMIT), "--config", str(r.CFG), "--wait-seconds", "60",
               "tp4", LABEL, "--", "timeout", "-k", "95s", str(BATCH.TIMEOUT+170)+"s", *PROG, "run", pin]
        q.log("main", tag=LABEL)
        with (HERE/"run.log").open("a") as sink:
            ret = sp.run(cmd, cwd=r.HOME[32], stdout=sink, stderr=sp.STDOUT)
        paths = list(r.N.glob(LABEL+".*"))
        if ret.returncode == 75 and not paths:
            time.sleep(6)
            continue
        need(ret.returncode == 0 and len(paths) == 1 and q.read(paths[0]/"exit_code") == 0, "terminal")
        break
    q.log("released", owner=paths[0].name)
    rec = json.loads(sp.check_output([*PROG, "audit", pin], cwd=r.HOME[32], timeout=400))
    q.save(HERE/"audit.json", rec)
    q.save(HERE/"terminal.json", dict(formal=False, lossless=False, decision=rec["decision"]))


def main(act, pin):
    need(HERE.name.startswith("tw295-path.") and HERE.parent == host.NEW, "scope")
    q.checked(HERE, pin)
    q.checked(SOURCE, PIN)
    for line in (SOURCE/"launch.sha256").read_text().splitlines():
        h, f = line.split()
        q.pin(HERE/f, h)
    q.pin(REVIEW, OUT)
    need(q.read(REVIEW)["output_exact"] and not q.read(REVIEW)["phase_complete"] and
         (HERE/"phase295.py").read_bytes() == (HERE/"site/q295_phase.py").read_bytes(), "parent")
    with ExitStack() as stack:
        host.bind(stack, PREV, 32)
        if act != "watch":
            need(act in ("check","run","audit"), "mode")
            if act != "check":
                need(q.read(CLAIM) == q.read(HERE/"identity.json") and q.read(CLAIM)["launch"] == pin,
                     "claim")
            return child(stack, act, pin)
        prior.ready()
        need(not CLAIM.exists() and not list(r.N.glob("tw295-q*")), "duplicate")
        ident = dict(folder=HERE.name, pid=os.getpid(), launch=pin, stop=host.STOP, formal=False,
                     ticks=int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]))
        q.save(CLAIM, ident)
        q.save(HERE/"identity.json", ident)
        try:
            watch(pin)
        except BaseException as e:
            q.save(HERE/"failure.json", dict(error=str(e)[:240]))
            raise


if __name__ == "__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2])

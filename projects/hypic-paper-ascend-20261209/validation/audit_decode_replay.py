"""Audit only the diagnostic replay probe. A pass cannot qualify performance."""
import json
from pathlib import Path
import re
import statistics
import sys

import audit_hypic_34 as gate
import stage_budget


def receipts(root, count, full):
    expected = list(range(1, count+1))
    layers = None
    workers = {}
    identities = set()
    expected_names = [f"language_model.model.layers.{i}.linear_attn" for i in range(64) if i % 4 != 3]
    checks = set(range(5, count+1)) if full else {5, 6, 7, 16, 64, 128, 180}
    for rank in range(4):
        raw = (root/"trace"/f"graph-{rank}.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        gate.require(len({r["pid"] for r in rows}) == 1
                     and all(r["rank"] == rank and r["event"] in {"installed", "capture", "step"}
                             for r in rows), "rank, identity or mismatch")
        pid = rows[0]["pid"]
        gate.require(type(pid) is int and pid > 0 and pid not in identities, "worker PID collision")
        identities.add(pid)
        gate.require([r["event"] for r in rows] == ["step"]*4 + ["installed"] + ["capture"]*48
                     + ["step"]*(count-4), "event order")
        actions = [r for r in rows if r["event"] == "step"]
        gate.require([r["step"] for r in actions] == expected and count >= 8, "coverage")
        installed = [r for r in rows if r["event"] == "installed"]
        gate.require(len(installed) == 1 and installed[0]["step"] == 5, "activation")
        captures = [r for r in rows if r["event"] == "capture"]
        names = [r["prefix"] for r in captures]
        gate.require(len(names) == len(set(names)) == 48 and all(r["step"] == 5 for r in captures),
                     "capture")
        gate.require(names == expected_names, "unexpected GDN layer IDs")
        for i, record in enumerate(captures):
            conv, state = record["cache"]
            gate.require(record["layers"] == record["checked"] == i and
                         conv[0] == state[0] > 0 and conv[1:] == [4, 2560] and state[1:] == [12, 128, 128],
                         "capture counter or cache geometry")
        if layers is None:
            layers = names
        gate.require(names == layers, "different layer order")
        for r in actions:
            gate.require(r["layers"] == (48 if r["step"] >= 5 else 0)
                         and r["checked"] == (48 if r["step"] in checks else 0), "counter")
        workers[str(rank)] = dict(replays=sum(r["layers"] for r in actions),
                                  exact_checks=sum(r["checked"] for r in actions),
                                  log_sha256=gate.sha(raw))
    return dict(steps_per_rank=count-4, checked_steps=sorted(checks.intersection(expected)),
                layers_sha256=gate.digest(layers), ranks=workers)


def inspect(root, prompts, reader, control):
    d = gate.locate(root)
    rows, argv, stats = gate.audit_arm(d, prompts, reader, control)
    plan = gate.read(d/"ENTRY_PLAN.json")
    gate.require(plan["formal_comparison"] is False, "diagnostic only")
    if not control:
        gate.require(gate.read(d/"REPLAY_PROBE.json")["complete"] is True, "incomplete probe")
        gate.require(plan["plugin_sha256"] == plan["observer_sha256"] and
                     plan["candidate_installed"] is True, "probe identity")
    times = [float(t) for t in re.findall(
        r"Iteration\(\d+\): 0 context requests, 0 context tokens, 32 generation requests, "
        r"64 generation tokens, iteration elapsed time: ([0-9.]+) ms", (d/"server.stdout").read_text())]
    gate.require(len(times) == stats["pure_bs32_ticks"], "step alignment")
    return d, rows, argv, stats, plan, times


def sequence_evidence(root):
    import check_sampler_trace as trace
    r = trace.check(root)
    frames = [json.loads(s) for s in (root/"trace"/"rank-0.jsonl").read_text().splitlines()]
    layout = [[[row[k] for k in trace.SCHEDULE if k != "rid"] for row in f["rows"]] for f in frames]
    order = [item["key"] for f in frames for item in f["rows"] if item["start"] == 16128]
    gate.require(sorted(order) == trace.KEYS, "missing prefill starts")
    return dict(order=order, steps=len(frames), layout=gate.digest(layout), sampler=r,
                sha256=[gate.sha((root/"trace"/f"rank-{i}.jsonl").read_bytes()) for i in range(4)])


def verify_trace(a, b, pa, pb):
    sampler = gate.sha(Path(__file__).with_name("trace_bs.py").read_bytes().replace(b"\r\n", b"\n"))
    gate.require(pa["observer_sha256"] == pb["sampler_sha256"] == sampler, "worker sampler identity")
    x, y = sequence_evidence(a), sequence_evidence(b)
    workers = [json.loads((b/"trace"/f"graph-{i}.jsonl").read_text().splitlines()[0])["pid"]
               for i in range(4)]
    gate.require(len(set(workers)) == 4 and set(workers) == set(y["sampler"]["workers"]), "worker ids")
    return dict(native=x, replay=y, same_layout=x["layout"] == y["layout"],
                same_order=x["order"] == y["order"],
                same_targets=x["sampler"]["targets"] == y["sampler"]["targets"])


def audit(native, candidate, inputs, tools):
    prompts = gate.freeze(inputs)
    reader = gate.load_reader(tools)
    a, left, ac, sa, pa, ta = inspect(native, prompts, reader, True)
    b, right, bc, sb, pb, tb = inspect(candidate, prompts, reader, False)
    burst = pb.get("simultaneous", False)
    gate.require(ac == bc and pa.get("requested_order") == pb["requested_order"], "different setup")
    gate.require(pa["candidate_installed"] is False and pa.get("primed_rows", 0) == pb["primed_rows"],
                 "different priming")
    if burst:
        gate.require(pb["requested_order"] is None and pb["primed_rows"] == 0
                     and all(not (d/"projection-prime.json").exists() for d in (a, b)),
                     "unexpected prime or order")
    else:
        gate.require(len(pb["requested_order"]) == 32, "missing diagnostic order")
    gate.require((a/"RUNTIME_IDENTITY.json").read_bytes() == (b/"RUNTIME_IDENTITY.json").read_bytes(),
                 "different runtime")
    full = "sampler_sha256" in pb
    pin = ("a75dd748bdc4e8d07ad2dff0e00d02a60f0d33206174280b5bbb8ce325042134" if full else
           "d4253a570a55896552a62251bb37003d9199a1cc4a65365a79adff81d17fb09e")
    gate.require(pb["plugin_sha256"] == pin, "unrecognized graph plugin")
    replay = receipts(b, sb["pure_bs32_ticks"], full)
    if burst:
        sampler = gate.sha(Path(__file__).with_name("trace_bs.py").read_bytes().replace(b"\r\n", b"\n"))
        gate.require(full and pb["sampler_sha256"] == sampler, "full verification required")
        evidence = sequence_evidence(b)
        gate.require(evidence["sampler"]["workers"] == [
            json.loads((b/"trace"/f"graph-{i}.jsonl").read_text().splitlines()[0])["pid"]
            for i in range(4)], "worker mismatch")
        replay["simultaneous_candidate"] = evidence
    elif full:
        replay["trace"] = verify_trace(a, b, pa, pb)
    checked = set(replay["checked_steps"])
    plain = [t for i, t in enumerate(tb, 1) if i > 4 and i not in checked]
    gate.require(full or bool(plain), "unobserved replay")
    return dict(control=native.name, candidate=candidate.name, plugin_sha256=pb["plugin_sha256"],
                formal_qualified=False, simultaneous=burst, input_sha256=gate.INPUT,
                comparison=gate.compare(left, right), native_http=sa, candidate_http=sb,
                probe=replay, diagnostic_only_ms=dict(
                    first_capture_and_verify=tb[4], steady_replay_median=statistics.median(plain) if plain else None,
                    all_full_steps_median=statistics.median(tb), all_full_steps_total=sum(tb),
                    observed_native_full_median=statistics.median(ta)),
                stages=[stage_budget.estimate(p) for p in (native, candidate)])


if __name__ == "__main__":
    result = audit(*map(Path, sys.argv[1:]))
    print(json.dumps(result, indent=2))
    if not result["comparison"]["full_token_match"]:
        sys.exit(2)
    if result["simultaneous"] and result["probe"].get("simultaneous_candidate"):
        sys.exit(0)
    proof = result["probe"].get("trace")
    sys.exit(0 if proof and proof["same_layout"] and proof["same_targets"] and proof["same_order"] else 3)

"""Cross-rank diagnostic for the two bounded native MTP1 profile windows.

Usage: python -B screen_replay.py PARSED_ROOT costs.json
       python -B screen_replay.py --self-test
The budget rows are A1 and A2 in stage_budget.py order. A third (B) is ignored.
Durations are per recorded step, not critical-path or recoverable time.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import audit_profile_windows as profile

RANKS = "0123"
STEPS = {"mixed": 2, "decode": 3}
FIELDS = ("Wait", "Elapse", "Synchronization", "Transit", "Idle")
TARGET = 0.15


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode())


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key " + key)
        result[key] = value
    return result


def milliseconds(value, label):
    require(type(value) in (str, int, float), "invalid time " + label)
    value = float(value)
    require(math.isfinite(value) and value >= 0, "invalid time " + label)
    return value


def collect(data, count):
    collective = json.loads(data, object_pairs_hook=unique)["step"]["collective"]
    table = {}
    for key, record in collective.items():
        if not key.startswith("hcom_allReduce_"):
            continue
        name, _, suffix = key.partition("@")
        require(suffix and name not in table, "missing or ambiguous operation ID " + key)
        info = record["Communication Time Info"]
        table[name] = {field: milliseconds(info[field + " Time(ms)"], name + "/" + field)
                       for field in FIELDS}
    require(len(table) == count, f"expected {count} allReduce calls, got {len(table)}")
    return table


def window(phase, windows, blobs):
    steps = STEPS[phase]
    calls = steps * 132
    require(set(windows) == set(blobs) == set(RANKS), phase + " missing rank")
    geometry = windows["0"]["geometry"]
    require(len(geometry) == steps, phase + " window length")
    for batch, rows, spec in geometry:
        require((batch, rows, spec) == (32, 64, 32) if phase == "decode"
                else 10 <= spec <= 25 and spec <= batch and rows > 6400, phase + " geometry")
    tables = {}
    ranks = {}
    for rank in RANKS:
        w = windows[rank]
        require(w["steps"] == steps and w["geometry"] == geometry, phase + " rank geometry")
        width, union, gaps = (milliseconds(w[k], k) for k in
                              ("window_per_step_ms", "recorded_union_ms", "gaps_ms"))
        # inspect() rounds each field independently to 0.001 ms.
        require(width > 0 and abs(width - union - gaps) <= 0.00151, "union gap accounting")
        table = tables[rank] = collect(blobs[rank], calls)
        require(table.keys() == tables["0"].keys(), phase + " allReduce ID mismatch " + rank)
        means = {k.lower(): round(math.fsum(row[k] for row in table.values()) / steps, 6)
                 for k in FIELDS}
        ranks[rank] = dict(communication_sha256=digest(blobs[rank]),
                           allreduce_ms_per_step=means, shortest_wait_count=0,
                           unique_shortest_wait_count=0, window_per_step_ms=width,
                           recorded_union_ms=union, gaps_ms=gaps,
                           gap_fraction=round(gaps / width, 6))
    minima = []
    tied = 0
    for name in sorted(tables["0"]):
        waits = {rank: tables[rank][name]["Wait"] for rank in RANKS}
        minimum = min(waits.values())
        minima.append(minimum)
        winners = [r for r in RANKS if waits[r] == minimum]
        tied += len(winners) > 1
        for r in winners:
            ranks[r]["shortest_wait_count"] += 1
            ranks[r]["unique_shortest_wait_count"] += len(winners) == 1
    return dict(steps=steps, geometry=geometry, aligned_allreduces=calls,
                aligned_names_sha256=fingerprint(sorted(tables["0"])),
                tied_min_calls=tied, min_wait_ms_per_step=round(math.fsum(minima) / steps, 6),
                ranks=ranks)


def budget(arm):
    wall = arm["wall_s"]
    stages = arm["stages"]
    names = ("context", "K1_full", "other_decode")
    require(set(stages) == set(names), "stage set")
    require(all(type(s["steps"]) is int and s["steps"] > 0 and
                type(s["seconds"]) in (int, float) and s["seconds"] > 0
                for s in stages.values()), "invalid stage")
    require(type(wall) in (float, int) and wall > 0 and
            .93 < sum(s["seconds"] for s in stages.values()) / wall <= 1.01, "timing boundary")
    needed = wall * TARGET / (1 + TARGET)

    def cost(*keys):
        seconds = sum(stages[k]["seconds"] for k in keys)
        steps = sum(stages[k]["steps"] for k in keys)
        return dict(steps=steps, seconds=round(seconds, 6),
                    required_ms_per_step=round(needed * 1000 / steps, 6),
                    required_fraction=round(needed / seconds, 6),
                    within_stage_budget=needed <= seconds)

    return dict(run=arm["run"], wall_s=wall, target_saved_s=round(needed, 6),
                K1_full_only=cost("K1_full"), all_decode=cost("K1_full", "other_decode"))


def screen(windows, communications, costs):
    arms = json.loads(costs, object_pairs_hook=unique)
    require(isinstance(arms, list) and len(arms) in (2, 3), "expected [A1, A2, optional B]")
    require(set(windows) == set(communications) == set(STEPS), "profile phases")
    result = dict(schema="hypic.cross-rank-opportunity/v1",
                  qualified=False, measured_gain_pct=None, target_throughput_pct=15,
                  interpretation=[
                      "Diagnostic only. Per-call min wait summed over aligned names / steps.",
                      "Shortest counts include ties. Gaps are per-rank complements of stream unions.",
                      "Do not add waits, streams, gaps or ranks. No critical-path savings inferred.",
                      "Required reductions use unprofiled A1/A2 only, assuming equal work and no other changes.",
                      "Preserve numerical gates, 34 full streams and three formal pairs before any gain claim."],
                  windows_sha256=fingerprint(windows), costs_file_sha256=digest(costs),
                  native_sha256=fingerprint(arms[:2]), ignored_arms=len(arms) - 2,
                  controls=[budget(a) for a in arms[:2]],
                  windows={phase: window(phase, windows[phase], communications[phase])
                           for phase in STEPS})
    result["summary_sha256"] = fingerprint(result)
    return result


def analyze(root, costs_path):
    windows = profile.analyze(root)
    comm = {}
    for phase in STEPS:
        by_rank = comm[phase] = {}
        for folder in (root / phase).rglob("ASCEND_PROFILER_OUTPUT"):
            match = re.search(r"bound-rank([0-3])(?![0-9])", folder.relative_to(root).as_posix())
            require(match and match[1] not in by_rank, phase + " ambiguous rank")
            by_rank[match[1]] = (folder / "communication.json").read_bytes()
    return screen(windows, comm, costs_path.read_bytes())


def self_test():
    windows, comm = {}, {}

    def encode(v):
        return json.dumps(v).encode()

    def fixture(rank, steps):
        collective = {"other": {}}
        for i in range(132 * steps):
            # One tie per step. Rotate the winner so min(sum) != sum(min).
            wait = 1 if i % 132 == 0 or i % 4 == int(rank) else 2
            info = {k + " Time(ms)": wait if k == "Wait" else 3 for k in FIELDS}
            collective[f"hcom_allReduce__{i}_0_1@{10+int(rank)}"] = {"Communication Time Info": info}
        return {"step": {"collective": collective}}

    for phase, steps in STEPS.items():
        g = [32, 64, 32] if phase == "decode" else [16, 8064, 14]
        windows[phase] = {r: dict(geometry=[g] * steps, steps=steps,
                                  window_per_step_ms=500, recorded_union_ms=495, gaps_ms=5)
                          for r in RANKS}
        comm[phase] = {r: encode(fixture(r, steps)) for r in RANKS}
    stages = {k: dict(steps=n, seconds=s) for k, n, s in
              [("context", 60, 65), ("K1_full", 100, 30), ("other_decode", 50, 20)]}
    arms = [dict(run=k, wall_s=115, stages=stages) for k in ["A1", "A2"]]
    report = screen(windows, comm, encode(arms + [None]))
    require(report.pop("summary_sha256") == fingerprint(report), "fingerprint")
    require(report["controls"] == screen(windows, comm, encode(arms))["controls"], "ignored B")
    a = report["controls"][0]
    require(a["target_saved_s"] == 15 and a["K1_full_only"]["required_ms_per_step"] == 150
            and a["all_decode"]["required_ms_per_step"] == 100, "throughput math")
    for name, result in report["windows"].items():
        steps = STEPS[name]
        r = result["ranks"]["1"]
        require(result["min_wait_ms_per_step"] == 132 and result["tied_min_calls"] == steps
                and r["shortest_wait_count"] == 34 * steps
                and r["unique_shortest_wait_count"] == 33 * steps
                and r["allreduce_ms_per_step"]["wait"] == 230 and r["gap_fraction"] == .01,
                "aligned names, ties and gaps")
    for defect in ("duplicate", "mismatch", "missing", "nan"):
        bad = fixture("3", 3)
        table = bad["step"]["collective"]
        key = next(k for k in table if k.startswith("hcom_"))
        if defect == "duplicate":
            table[key.split("@")[0] + "@99"] = table[key]
        elif defect == "mismatch":
            table["hcom_allReduce__extra@77"] = table.pop(key)
        elif defect == "missing":
            del table[key]
        else:
            table[key]["Communication Time Info"]["Wait Time(ms)"] = "nan"
        comm["decode"]["3"] = encode(bad)
        try:
            screen(windows, comm, encode(arms))
        except ValueError:
            continue
        raise AssertionError("accepted " + defect)
    print("PASS aligned minima, ties, union gaps, A1/A2 budget, hashes and four rejection paths")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("parsed_root", type=Path)
        parser.add_argument("costs", type=Path)
        args = parser.parse_args()
        print(json.dumps(analyze(args.parsed_root, args.costs), indent=2, allow_nan=False))

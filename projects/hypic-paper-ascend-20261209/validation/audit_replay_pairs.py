"""Audit one prespecified 3-pair GDN replay campaign without importing a model.

python3 -B audit_replay_pairs.py MANIFEST F U
F is the frozen input file. U holds the pinned verify_c32.py and HTTP client.
Exit 0 means six comparable timing arms. Performance decisions are explicit
fields. Same-schedule verification and burst ID variation are separate.
"""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import re
import statistics
import sys

import audit_hypic_34 as gate
from audit_hypic_34 import require
import stage_budget


ORDER = ["A1", "B1", "B2", "A2", "A3", "B3"]
QUALIFICATIONS = [
    "d3499bc0eda11f38ee4bfc40da27f40d640f1d5f8c5fadc11fe7fa5f4aef48e8",
    "9ead354ef2dcf38cf328dd1fa5fe0e8358a82eb41fffd70513d7e27d6eb7c391",
]
THROUGHPUT = "output_tokens_per_second"
METRICS = (THROUGHPUT, "mean_ttft_ms", "mean_tpot_ms", "mean_e2e_s")


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key: " + key)
        result[key] = value
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique)


def qualify(manifest):
    require(manifest["protocol"] == "same-schedule-v1" and manifest["order"] == ORDER,
            "wrong admission protocol or pair order")
    for field in ("launcher_sha256", "plugin_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", manifest[field]), "invalid " + field)
    refs = manifest["qualifications"]
    require([r["sha256"] for r in refs] == QUALIFICATIONS, "wrong admission reports")
    results = []
    for i, ref in enumerate(refs):
        path = Path(ref["path"])
        require(path.is_absolute(), "qualification path")
        raw = path.read_bytes()
        require(gate.sha(raw) == QUALIFICATIONS[i], "qualification bytes changed")
        report = decode(raw)
        match = report["comparison"]
        require(match["full_token_match"] is True and match["stream_matches"] == 34
                and match["first_difference"] is None and match["mismatches"] == [],
                "same-schedule output mismatch")
        evidence = report["pair"] if i else report["probe"]["trace"]
        require(all(evidence[k] is True for k in ("same_order", "same_layout", "same_targets")),
                "same-schedule proof incomplete")
        workers = report["workers"] if i else report["probe"]
        expected = workers["steps_per_rank"] * 48
        require(set(workers["ranks"]) == set("0123") and expected > 0 and
                all(w["exact_checks"] == w["replays"] == expected
                    for w in workers["ranks"].values()), "missing per-layer verification")
        results.append(dict(sha256=ref["sha256"], matched_streams=34, exact_checks=4*expected))
    return results


def workers(directory, ticks, plugin):
    require(type(ticks) is int and ticks > 4, "no measured replay step")
    paths = [directory / f"graph-{rank}.jsonl" for rank in range(4)]
    require(set(directory.glob("graph-*.jsonl")) == set(paths), "graph worker set")
    result = {}
    pids = set()
    for rank, path in enumerate(paths):
        raw = path.read_bytes()
        lines = raw.splitlines()
        require(len(lines) == ticks, f"rank {rank} missing or extra steps")
        pid = None
        for step, line in enumerate(lines, 1):
            row = decode(line)
            if step == 1:
                pid = row["pid"]
                require(type(pid) is int and pid > 0 and pid not in pids, "worker PID collision")
                pids.add(pid)
            layers = 48 if step >= 5 else 0
            require(all(type(row[k]) is int for k in ("rank", "pid", "step", "layers", "checked", "graphs"))
                    and row["rank"] == rank and row["pid"] == pid and row["step"] == step
                    and row["checked"] == 0 and row["layers"] == row["graphs"] == layers
                    and row["plugin_sha256"] == plugin, f"invalid replay rank {rank} step {step}")
        result[str(rank)] = dict(pid=pid, steps=ticks, active_steps=ticks-4, replays=(ticks-4)*48,
                                 log_sha256=gate.sha(raw))
    return result


def inspect_arm(root, label, manifest, prompts, reader):
    require(label in ORDER, "unknown arm")
    native = label.startswith("A")
    d = gate.locate(root)
    require(d.name == ("native" if native else "candidate"), "wrong arm directory")
    raw = (d/"ENTRY_PLAN.json").read_bytes()
    plan = decode(raw)
    require(plan["arm"] == label and plan["candidate_installed"] is (not native)
            and plan["launcher_sha256"] == manifest["launcher_sha256"]
            and plan["plugin_sha256"] == (None if native else manifest["plugin_sha256"]),
            f"{label} source or arm drift")
    require(plan["formal_comparison"] is True and plan["simultaneous"] is True
            and all(plan[k] is False for k in ("ordered", "profiling", "verify", "sampler_trace"))
            and plan["primed_rows"] == 0 and plan.get("requested_order") is None
            and not (d/"projection-prime.json").exists() and not (d/"trace").exists(),
            f"{label} diagnostic or ordered arm")
    terminal = gate.read(d/"NATIVE_RAW_ARM_RESULT.json")
    require(terminal["complete"] is True and terminal["candidate_activated"] is (not native)
            and terminal.get("error") is None, f"{label} incomplete or inactive")
    rows, argv, stats = gate.audit_arm(d, prompts, reader, native, plan=plan)
    metrics = {k: stats[k] for k in METRICS}
    require(all(math.isfinite(v) and v > 0 for v in metrics.values()), f"{label} invalid timing")
    runtime = (d/"RUNTIME_IDENTITY.json").read_bytes()
    require(bool(decode(runtime)), "empty runtime identity")
    budget = stage_budget.estimate(d)
    ticks = stats["pure_bs32_ticks"]
    require(budget["wall_s"] == stats["wall_s"] and budget["stages"]["K1_full"]["steps"] == ticks,
            f"{label} wall or measured steps drifted")
    if native:
        require(not (d/"workers").exists(), "unexpected native workers")
    logs = {} if native else workers(d/"workers", ticks, manifest["plugin_sha256"])
    measured = [rows[k] for k in gate.KEYS[2:]]
    duration = max(r["done_ns"] for r in measured) - min(r["submit_ns"] for r in measured)
    require(type(duration) is int and duration > 0 and stats["wall_s"] == duration / 1e9,
            "invalid burst duration")
    summary = dict(arm=label, root=str(d), metrics=metrics, budget=budget, workers=logs,
                   start_ns=min(v["submit_ns"] for v in rows.values()),
                   end_ns=max(v["done_ns"] for v in rows.values()), measured_wall_ns=duration,
                   pure_bs32_ticks=ticks, entry_sha256=gate.sha(raw), argv_sha256=gate.digest(argv),
                   runtime_sha256=gate.sha(runtime), server_sha256=gate.sha((d/"server.stdout").read_bytes()),
                   sse_index_sha256=stats["sse_index_sha256"], output_ids_sha256=stats["output_ids_sha256"])
    return summary, rows


def audit_one(root: Path, label: str, manifest: dict, prompts, reader) -> dict:
    """Check a closed MAIN arm while the campaign is still collecting other arms."""
    qualify(manifest)
    return inspect_arm(root, label, manifest, prompts, reader)[0]


def improvements(a, b):
    # Equal fixed output count. Use integer ns so exactly +15% stays at the threshold.
    x, y = a["measured_wall_ns"], b["measured_wall_ns"]
    return {k: (100*(x-y)/y if k == THROUGHPUT else
                100*(a["metrics"][k]-b["metrics"][k])/a["metrics"][k]) for k in METRICS}


def summarize(arms):
    pairs = []
    for i in range(1, 4):
        a, b = arms[f"A{i}"], arms[f"B{i}"]
        pairs.append(dict(round_id=i, order=ORDER[2*i-2:2*i], native=a["metrics"], candidate=b["metrics"],
                          improvement_pct=improvements(a, b)))

    def aggregate(func):
        return {key: {k: func(row[key][k] for row in pairs) for k in METRICS}
                for key in ("native", "candidate", "improvement_pct")}

    median = aggregate(statistics.median)
    percent = median["improvement_pct"][THROUGHPUT]
    return dict(pairs=pairs, mean=aggregate(statistics.fmean), median=median,
                positive_is_better=True, primary="median of three paired output throughput changes",
                median_throughput_ge_15pct=percent >= 15, median_throughput_gt_15pct=percent > 15)


def audit(manifest_path, inputs, tools):
    raw = manifest_path.read_bytes()
    manifest = decode(raw)
    proofs = qualify(manifest)
    roots = manifest["arms"]
    require(set(roots) == set(ORDER) and all(Path(root).is_absolute() for root in roots.values()),
            "expected six absolute stage paths")
    prompts, reader = gate.freeze(inputs), gate.load_reader(tools)
    arms, streams = {}, {}
    previous = None
    for label in ORDER:
        arm, streams[label] = inspect_arm(Path(roots[label]), label, manifest, prompts, reader)
        require(arm["start_ns"] < arm["end_ns"], f"{label} invalid timestamps")
        if previous is not None:
            require(previous["end_ns"] <= arm["start_ns"], f"{label} out of order or overlapping")
            require(all(previous[k] == arm[k] for k in ("runtime_sha256", "argv_sha256")),
                    f"{label} runtime or server arguments changed")
        arms[label] = previous = arm
    require(len({v["root"] for v in arms.values()}) == 6, "repeated arm")
    variation = {}
    for i in range(1, 4):
        variation[f"A{i}:B{i}"] = gate.compare(streams[f"A{i}"], streams[f"B{i}"])
    within = {}
    for side in "AB":
        for i, j in combinations(range(1, 4), 2):
            x, y = f"{side}{i}", f"{side}{j}"
            comparison = gate.compare(streams[x], streams[y])
            within[f"{x}:{y}"] = comparison["stream_matches"]
    return dict(schema="gdn.replay.paired-timing/v1", valid_campaign=True,
                protocol=manifest["protocol"], manifest_sha256=gate.sha(raw), order=ORDER,
                frozen_input_sha256=gate.INPUT, plugin_sha256=manifest["plugin_sha256"],
                launcher_sha256=manifest["launcher_sha256"], same_schedule_passed=True,
                qualifications=proofs, timing_per_value_verified=False, arms=arms,
                burst_id_variation=dict(pairs=variation, within_arm_stream_matches=within,
                                        used_for_admission=False),
                **summarize(arms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "inputs", "tools"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.manifest, args.inputs, args.tools)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (OSError, KeyError, TypeError, ValueError, IndexError, AssertionError, ImportError,
            ArithmeticError, RuntimeError) as exc:
        print(json.dumps(dict(valid_campaign=False, error=str(exc))))
        return 1


if __name__ == "__main__":
    sys.exit(main())

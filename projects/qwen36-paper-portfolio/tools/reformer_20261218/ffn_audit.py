"""Audit the immutable owner output against the original private capture."""
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys
import ffn_replay as run
from audit_tw import check, read, sha

ARMS = run.ARMS


def valid(value):
    return type(value) is int and value > 0


def summarize(geometry, workers):
    step, layer, n = geometry
    check(len(workers) == 4, "incomplete ranks")
    for w in workers:
        check((w["step"], w["layer"], w["rows"]) == geometry
              and w["cut"] == ((n + 23) // 24) * 12, "geometry mismatch")
        check(w.get("complete") is True and w["trace"] == {arm: [] for arm in ARMS}
              and len(w["samples"]) == run.WARM + run.PAIRS, "incomplete or divergent replay")
        check(set(w["memory"]) == set(ARMS), "missing memory arm")
        for m in w["memory"].values():
            check(m["failed"] == [] and valid(m["base"]) and valid(m["through_ffn"])
                  and valid(m["peak"]) and m["through_ffn"] <= m["peak"], "invalid memory pass")
    times = {arm: [] for arm in ARMS}
    peaks = {arm: [] for arm in ARMS}
    for i, group in enumerate(zip(*(w["samples"] for w in workers))):
        for row in group:
            check(row["order"] == run.sequence(i) and set(row["values"]) == set(ARMS), "arm order")
        for arm in ARMS:
            samples = [row["values"][arm] for row in group]
            for x in samples:
                check(x["failed"] == [] and valid(x["base"]) and valid(x["peak"])
                      and type(x["ms"]) in (int, float) and isfinite(x["ms"]) and x["ms"] > 0,
                      "invalid timed arm")
            if i >= run.WARM:
                times[arm].append(max(x["ms"] for x in samples))
                peaks[arm].append(max(x["peak"] for x in samples))
    details = {}
    for arm in ARMS:
        details[arm] = dict(median_ms=median(times[arm]), peak_bytes=max(peaks[arm]),
                            through_ffn_bytes=max(w["memory"][arm]["through_ffn"] for w in workers))
    def compare(a, b):
        return dict(median_paired_ms_saved=median(x - y for x, y in zip(times[a], times[b])),
                    wins=sum(x > y for x, y in zip(times[a], times[b])),
                    peak_bytes_saved=details[a]["peak_bytes"] - details[b]["peak_bytes"],
                    through_ffn_bytes_saved=details[a]["through_ffn_bytes"] - details[b]["through_ffn_bytes"])
    return dict(step=step, layer=layer, rows=n, arms=details, blocks_vs_native=compare("native", "blocks"),
                weave_vs_native=compare("native", "weave"), joint_vs_native=compare("native", "weave_blocks"),
                blocks_on_weave=compare("weave", "weave_blocks"))


def audit(candidate, folder):
    config, _ = run.plan(candidate)
    check(read(folder.parent / "exit_code") == 0, "missing clean owner exit")
    run.tw_inputs.private(folder)
    receipts = [folder / f"rank-{i}.json" for i in range(4)]
    check(set(folder.iterdir()) == set(receipts) and not any(p.is_symlink() for p in receipts),
          "unexpected receipts")
    reports = [read(p) for p in receipts]
    for i, r in enumerate(reports):
        check((r["rank"], r["physical"]) == (i, i+2) and r["config"] == config
              and len(r["frames"]) == len(run.FRAMES), "rank or source mismatch")
    rows = [summarize(g, [r["frames"][i] for r in reports]) for i, g in enumerate(run.FRAMES)]
    # Conservative screen for a subsequent service experiment. Never a token
    # correctness decision or a throughput estimate.
    promote = all(x["blocks_on_weave"]["peak_bytes_saved"] > 0
                  and x["blocks_on_weave"]["median_paired_ms_saved"] >= 0 for x in rows)
    return dict(config=config, ranks_sha256=[sha(p) for p in receipts], frames=rows,
                exact_capture_replay=True, supports_further_weave_trial=promote, model_claim=False)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2])), sort_keys=True, allow_nan=False))

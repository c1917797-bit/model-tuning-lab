"""Rank-aware diagnostic summary. No request IDs, tokens or tensors in the output."""
from argparse import ArgumentParser
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median

SAMPLE = [2, 8, 17, 26, 35, 44, 53, 62, 69]
COUNTS = dict(gdn_core=48, fla_call=48, fla_kernel=48, attention=16, fia_path=16)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def summarize(data):
    require(not data["formal_comparison"] and data["graph_logs_present"], "diagnostic graph only")
    for arm in ("A", "B"):
        item = data[arm]
        require(item["warm_apc"] == [0, 16128] and item["measured_apc"] == 16128
                and abs(item["wall_s"] * item["output_tok_s"] - 16384) < 1e-5, "arm changed")
    samples = data["event_times"]
    require(len(samples) == 4 and all([x["step"] for x in r] == SAMPLE for r in samples),
            "missing sample or TP rank")
    frames = [x for rank in samples for x in rank]
    counts = frames[0]["counts"]
    sampled = "sample_counts" in frames[0]
    elapsed = "sample_ms" if sampled else "total_ms"
    # Older audit_mix output renamed sampled milliseconds to total_ms and
    # dropped the call count. Shape-only labels belong to mixed_fx_time.
    require(sampled or not any(re.fullmatch(r"linear\.\d+x\d+", k) for k in counts),
            "ambiguous FX coverage: re-audit the raw timing files")
    if "gdn_core" in counts:
        require(counts == COUNTS, "unrecognized core coverage")
    else:
        require(any(k.startswith("linear.") for k in counts), "no projection")
    for e in frames:
        require(("sample_counts" in e) == ("sample_ms" in e) == sampled
                and ("total_ms" in e) != sampled, "mixed sampling formats")
        require(e["counts"] == counts and set(e[elapsed]) == set(counts)
                and all(type(v) is int and v > 0 for v in e["counts"].values()), "coverage drift")
        if sampled:
            offset = e["step"] % 8
            require(set(e["sample_counts"]) == set(counts) and all(
                type(e["sample_counts"][k]) is int and
                e["sample_counts"][k] == 1 + (n-1+(8-offset)%8)//8
                for k, n in counts.items()), "sample coverage drift")
        require(isfinite(e["forward_ms"]) and e["forward_ms"] > 0 and
                all(isfinite(x) and 0 <= x <= e["forward_ms"] for x in e[elapsed].values()),
                "invalid event interval")
    ms = sum(e["forward_ms"] for e in frames)
    rows = []
    for group in zip(*samples):
        h = group[0]
        require(len({(e["prefill_rows"], e["decode"]) for e in group}) == 1
                and h["decode"] > 0 and h["prefill_rows"] > 256, "mixed geometry")
        rank_ms = {k: [round(e[elapsed][k], 3) for e in group] for k in counts}
        if sampled:
            rows.append(dict(step=h["step"], prefill_rows=h["prefill_rows"], decode=h["decode"],
                             sample_counts=h["sample_counts"], rank_sample_ms=rank_ms))
            continue
        imbalance = {k: round(max(v)/median(v), 4) for k,v in rank_ms.items() if median(v) > 0}
        rows.append(dict(step=h["step"], prefill_rows=h["prefill_rows"], decode=h["decode"],
                         rank_ms=rank_ms, max_over_median=imbalance))
    if sampled:
        return dict(diagnostic_only=True, sampled=True, frames=len(frames),
                    sampling="i == 0 or i % 8 == step % 8 per label and rank, zero-based",
                    calls_per_rank_step=counts,
                    total_calls={k: sum(e["counts"][k] for e in frames) for k in counts},
                    sampled_calls={k: sum(e["sample_counts"][k] for e in frames) for k in counts},
                    rank_forward_ms=ms, samples=rows)
    pct = {k: round(100 * sum(e["total_ms"][k] for e in frames) / ms, 4) for k in counts}
    return dict(diagnostic_only=True, frames=len(frames), counts=counts, stream_pct=pct,
                rank_forward_ms=ms, samples=rows)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("audit", type=Path)
    print(json.dumps(summarize(json.loads(p.parse_args().audit.read_bytes())), allow_nan=False))

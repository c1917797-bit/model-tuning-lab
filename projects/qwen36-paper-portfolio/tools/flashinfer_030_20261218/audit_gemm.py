"""Native BF16 projection coverage, using only two pinned manifests and 12 CSVs.

Read-only CPU triage. The assumed speedup and phase durations are scenarios,
not W4A16 measurements, critical-path observations or an accuracy exemption.
"""

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import statistics
from decimal import Decimal
from pathlib import Path


ROOT = Path("/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z")
BASE = ROOT / "yyp-dynamic-48h-20261204T132413Z.qOJ3MWZz"
PURE = (BASE / "renewal-48h-20261206T132903Z.6dlzkvbe"
        / "read-native-B32-real-five-frame-operator-partition.hqbqOFV7" / "INDEPENDENT.json")
MIXED = (BASE / "v030-native-stock-mixed-timeline-offline-recovery.pkKb1usx"
         / "v3/model-run/STOCK_MIXED_DEVICE_TIMELINE_INDEPENDENT.json")
PURE_SHA = "718725235de26220cc16935ccf3ac9a903d40a086237bb302dee250a925aa712"
MIXED_SHA = "9b04ce87567bf30d4d2a72cfb0021587be7ad1a9432103ab1ef5ac0cdfa199b2"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def checked_path(path):
    resolved = path.resolve(strict=True)
    check(resolved == path and ROOT in resolved.parents and resolved.is_file(), "out of scope")
    return resolved


def read_checked(path, sha, length=None):
    raw = checked_path(path).read_bytes()
    check(length is None or len(raw) == length, "unexpected file size")
    check(hashlib.sha256(raw).hexdigest() == sha, "unexpected digest")
    return raw


# .agents/HANDOFF.md, native fixed-output diagnostic and profiles.
WALL = 129.016
MIXED_PHASE = 98.137
NEED = WALL * 15 / 115
LOCAL = 1.48  # Historical FP16 paper maximum, not a bound for these BF16 shapes.
SCOPES = ("all_mm", "wide", "other_mm", "k_gt_2n")
WIDE = {(1536, 5120), (5120, 8704), (4352, 5120), (5120, 4096), (5120, 3584)}
OPS = {"MatMulV2": "aclnnMatmul_MatMulCommon_MatMulV2",
       "MatMulV3": "aclnnMatmul_MatMulV3Common_MatMulV3"}


def expected(batch):
    pure = batch == 32
    m = 64 if pure else 3584 + 2 * batch
    layer_count = 325 if pure else 64
    result = {(m, 1536, 5120): layer_count, (m, 5120, 8704): layer_count,
              (m, 4352, 5120): layer_count, (m, 5120, 4096): 240 if pure else 48,
              (m, 5120, 3584): 85 if pure else 16, (m, 5120, 24): 240 if pure else 48}
    if pure:
        result.update({(64, 10240, 1280): 5, (64, 5120, 62080): 5, (32, 5120, 62080): 5})
    else:
        result[(2 * batch + 1, 5120, 62080)] = 1
    return result


def dims(raw):
    return [tuple(map(int, part.split(","))) for part in raw.strip('"').split(";")]


def project(row, op, pure):
    check(row["Op Name" if pure else "Name"] == OPS[op], "unknown matmul")
    check(row["Task Type" if pure else "Accelerator Core"] == "AI_CORE", "engine mismatch")
    check(row["Input Formats"].strip('"') == "ND;ND", "unexpected layout")
    check(row["Input Data Types"].strip('"') == "DT_BF16;DT_BF16"
          and row["Output Data Types"].strip('"') == "DT_BF16", "expected BF16")
    (m, k), (n, wk) = dims(row["Input Shapes"])
    check(k == wk and dims(row["Output Shapes"]) == [(m, n)], "incompatible projection")
    return m, k, n


def union(intervals):
    total = end = Decimal(0)
    for start, finish in sorted(intervals):
        total += max(Decimal(0), finish - max(end, start))
        end = max(end, finish)
    return total


def rank_scan(record, batch):
    pure = batch == 32
    ref = record["profile" if pure else "kernel_table"]
    raw = read_checked(Path(ref["path"]), ref["sha256"], ref["bytes"])
    task = "Task " if pure else ""
    spans = []
    by_shape = defaultdict(list)
    kernels = Counter()
    norms = []
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        check(row["Device_id"] == str(record["rank"]), "rank mismatch")
        start = Decimal(row[task + "Start Time(us)"])
        elapsed = Decimal(row[task + "Duration(us)"])
        check(start >= 0 and elapsed > 0, "timestamp invalid")
        interval = (start, start + elapsed)
        op = row["OP Type" if pure else "Type"]
        labels = set()
        if op in OPS:
            shape = project(row, op, pure)
            _, k, n = shape
            labels.add("all_mm")
            labels.add("wide" if (k, n) in WIDE else "other_mm")
            if k > 2 * n:  # Source audit heuristic, not a paper requirement.
                labels.add("k_gt_2n")
            by_shape[shape].append(interval)
            kernels[op] += 1
        elif op == "GemmaRmsNorm":
            norms.append(interval)  # Deliberately excluded from exact-name MatMul.
        spans.append((interval, labels))
    check({s: len(v) for s, v in by_shape.items()} == expected(batch), "shape/count drift")
    check(len(norms) == (20 if pure else 1), "unexpected normalization count")
    intervals = [x for x, _ in spans]
    span = max(end for _, end in intervals) - min(start for start, _ in intervals)
    occupied = union(intervals)
    norm_us = union(norms)
    ref_span = record["device_span_ms"] * 1000 if pure else record["observed_device_span_us"]
    check(abs(float(span) - ref_span) <= 1, "span drift")
    if not pure:
        named = record["named_device_families"]["GEMM_named"]
        reconstructed = union(norms + [x for x, labels in spans if "all_mm" in labels])
        check(named["tasks"] == sum(kernels.values()) + len(norms)
              and abs(float(reconstructed) - named["union_us_can_overlap_other_families"]) < 0.01,
              "mixed family mismatch")
    result = {"span_us": span, "norm_us": norm_us, "counts": kernels}
    for scope in SCOPES:
        active = [x for x, labels in spans if scope in labels]
        rest = [x for x, labels in spans if scope not in labels]
        total = union(active)
        only = occupied - union(rest)
        check(0 <= only <= total, "interval accounting")
        result[scope] = {"union": total, "exclusive": only, "overlap": total - only,
                         "internal_dup": sum(b - a for a, b in active) - total}
    result["shapes"] = {s: union(v) for s, v in by_shape.items()}
    return result


def median(values):
    return round(float(statistics.median(values)), 4)


def summarize(scans):
    check(all(s["counts"] == scans[0]["counts"] for s in scans), "asymmetric counts")
    out = {"per_rank": scans[0]["counts"], "span_us_median": median(s["span_us"] for s in scans),
           "excluded_norm_us_median": median(s["norm_us"] for s in scans)}
    for scope in SCOPES:
        def pct(scan):
            return float(100 * scan[scope]["exclusive"] / scan["span_us"])
        out[scope] = {
            "union_us_median": median(s[scope]["union"] for s in scans),
            "overlap_us_by_rank": [float(s[scope]["overlap"]) for s in scans],
            "within_us_max": float(max(s[scope]["internal_dup"] for s in scans)),
            "exclusive_pct_by_rank": [round(pct(s), 4) for s in scans],
            "exclusive_pct_median": median(pct(s) for s in scans),
        }
    out["shape_mkn_union_us_median"] = {"x".join(map(str, k)): median(s["shapes"][k] for s in scans)
                                        for k in sorted(scans[0]["shapes"])}
    return out


def scenario(groups, scope, field):
    # Choose the highest observed fraction in each phase independently.
    def share(batch):
        return max(float(s[scope][field] / s["span_us"]) for s in groups[batch])
    seconds = (WALL - MIXED_PHASE) * share(32) + MIXED_PHASE * max(share(16), share(24))
    save = seconds * (1 - 1 / LOCAL)
    return {"covered_s": round(seconds, 5), "save_s_H0": round(save, 5),
            "gain_pct_H0": round(100 * save / (WALL - save), 4),
            "gap_to_target_s": round(NEED - save, 5),
            "local_x_needed_H0": round(seconds / (seconds - NEED), 5) if seconds > NEED else None}


def main():
    check(Path.cwd() == ROOT, "run from the original execution root")
    pure = json.loads(read_checked(PURE, PURE_SHA))
    mixed = json.loads(read_checked(MIXED, MIXED_SHA))
    groups = {}
    for batch in (32, 16, 24):
        records = pure["each_rank"] if batch == 32 else mixed["rank_timelines"][str(batch)]
        check(sorted(r["rank"] for r in records) == list(range(4)), "incomplete TP rank set")
        groups[batch] = [rank_scan(r, batch) for r in sorted(records, key=lambda x: x["rank"])]
    result = {"native_only": True, "formal": False, "required_s": round(NEED, 5),
              "profile_summary": {k: summarize(v) for k, v in groups.items()},
              "scenario": {scope: {f: scenario(groups, scope, f) for f in ("union", "exclusive")}
                           for scope in SCOPES}}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()

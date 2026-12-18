"""Audit existing native Ascend FIA kernel timelines on the original node.

Run from the execution root via python3 -I -B. Uses only committed receipt
digests, profiler CSVs referenced by those receipts and adjacent DB metadata.
No model/tensor input, NPU access, subprocesses or output files.
"""
import csv
import hashlib
import io
import json
import sqlite3
import statistics
from contextlib import closing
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
KERNEL = "aclnnFusedInferAttentionScoreV3_FusedInferAttentionScore_FusedInferAttentionScore"
PMU = ("aic_mte2_ratio", "aic_mac_ratio", "aic_scalar_ratio", "aiv_vec_ratio", "cube_utilization(%)")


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


def attributes(path, pure):
    # The DB is supplementary metadata. The independent receipts bind only the CSVs.
    matches = (list(path.parents[1].glob("msprof*.db")) if pure
               else list(path.parent.glob("ascend_pytorch_profiler_*.db")))
    if len(matches) != 1:
        return None
    uri = checked_path(matches[0]).as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        return db.execute("""
            SELECT count(*), count(nullif(v.value, ''))
            FROM COMPUTE_TASK_INFO a JOIN STRING_IDS n ON a.name=n.id
            LEFT JOIN STRING_IDS v ON v.id=a.attrInfo WHERE n.value=?
        """, (KERNEL,)).fetchone()


def interval_union_us(intervals):
    end = Decimal(0)
    total = Decimal(0)
    for start, duration in sorted(intervals):
        check(start >= 0 and duration > 0, "invalid timestamp or duration")
        total += max(Decimal(0), start + duration - max(end, start))
        end = max(end, start + duration)
    return float(total)


def scan_rank(record, decodes, durations, counters):
    rank = record["rank"]
    pure = decodes == 32
    if pure:
        check(record["physical"] == rank + 2, "wrong historical physical device")
        span_us = record["device_span_ms"] * 1000
        reference_us = record["union_ms_including_overlap"]["full attention"] * 1000
    else:
        g = record["geometry"]
        check(str(record["recorded_device_id"]) == str(rank), "mixed device mismatch")
        check((g["context_rows"], g["context_tokens"], g["decode_rows"], g["decode_tokens"],
               g["drafts"]) == (1, 3584, decodes, 2 * decodes, decodes), "mixed geometry mismatch")
        span_us = record["observed_device_span_us"]
        reference_us = record["named_device_families"]["FIA"]["union_us_can_overlap_other_families"]
    ref = record["profile" if pure else "kernel_table"]
    path = Path(ref["path"])
    raw = read_checked(path, ref["sha256"], ref["bytes"])
    rows = decodes if pure else decodes + 1
    tokens = 2 * decodes + (0 if pure else 3584)
    shape = f"{tokens},6,256;6566,128,256;6566,128,256;2048,2048;{rows};{rows};{rows},266"
    task = "Task " if pure else ""
    intervals = []
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        if row["OP Type" if pure else "Type"] != "FusedInferAttentionScore":
            continue
        check(row["Op Name" if pure else "Name"] == KERNEL, "unexpected FIA implementation")
        check(row["Device_id"] == str(rank), "profile device mismatch")
        check(row["Task Type" if pure else "Accelerator Core"] == "MIX_AIC", "engine mismatch")
        check((row["Block Num"], row["Mix Block Num"]) == ("20", "40"), "grid mismatch")
        check(row["Input Shapes"].strip('"') == shape, "shape mismatch")
        check(row["Input Data Types"].strip('"').split(";")[:3] == ["DT_BF16"] * 3, "dtype mismatch")
        start = Decimal(row[task + "Start Time(us)"])
        elapsed = Decimal(row[task + "Duration(us)"])
        intervals.append((start, elapsed))
        durations.append(float(elapsed))
        if pure:
            for field, values in counters.items():
                values.append(float(row[field]))
    check(len(intervals) == (85 if pure else 16), "FIA call count mismatch")
    occupied = interval_union_us(intervals)
    # Legacy report rounded absolute timestamps to floating-point microseconds.
    check(abs(occupied - reference_us) <= 1, "FIA interval union mismatch")
    return occupied, occupied / span_us, attributes(path, pure)


def summarize(records, decodes):
    check(sorted(r["rank"] for r in records) == list(range(4)), "incomplete TP rank set")
    durations = []
    counters = {field: [] for field in PMU}
    scans = [scan_rank(r, decodes, durations, counters) for r in sorted(records, key=lambda x: x["rank"])]
    shares = [s for _, s, _ in scans]
    dbs = [x for _, _, x in scans if x is not None]
    result = {
        "calls": len(durations),
        "duration_us_median": round(statistics.median(durations), 3),
        "union_us_by_rank": [round(u, 2) for u, _, _ in scans],
        "span_pct_by_rank": [round(s * 100, 4) for s in shares],
        "span_pct_median": round(statistics.median(shares) * 100, 4),
        "supplementary_db_count": len(dbs),
        "db_fia_tasks": sum(n for n, _ in dbs),
        "db_nonempty_attr_info": sum(n for _, n in dbs),
    }
    if decodes == 32:
        result["counter_medians"] = {k: round(statistics.median(v), 4) for k, v in counters.items()}
    return result


def main():
    check(Path.cwd() == ROOT, "run from the original execution root")
    pure = json.loads(read_checked(PURE, PURE_SHA))
    mixed = json.loads(read_checked(MIXED, MIXED_SHA))
    check(pure["status"] == "VERIFIED_ACTUAL_NATIVE_PURE_DECODE_DEVICE_KERNEL_ATTRIBUTION"
          and pure["actual_npu"] is True and pure["formal"] is False, "unexpected pure verdict")
    check(pure["actual_steps"] == [[692, 64], [693, 64], [694, 63], [695, 63], [696, 64]],
          "wrong frame set")
    check(mixed["status"] == "PASS_BOUNDED_ACTUAL_STOCK_MIXED_DEVICE_TIMELINE"
          and mixed["formal_performance"] is False, "unexpected mixed verdict")
    result = {"native_only": True, "formal": False, "kernel": KERNEL, "grid": [20, 40],
              "pure_32_q2": summarize(pure["each_rank"], 32)}
    for rows in (16, 24):
        result[f"mixed_3584_{rows}_q2"] = summarize(mixed["rank_timelines"][str(rows)], rows)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

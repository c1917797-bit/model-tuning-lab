"""Validate and summarize a serial AddExample PipeUtilization capture on stdout."""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
from decimal import Decimal, InvalidOperation
from pathlib import Path


SIZES = (1024, 4096, 16384, 65536, 1048576)
METRICS = {
    "task_us": "Task Duration(us)",
    "core_us": "aicore_time(us)",
    "vec_us": "vec_time(us)",
    "scalar_us": "scalar_time(us)",
    "mte2_us": "mte2_time(us)",
    "mte3_us": "mte3_time(us)",
    "vec_ratio": "vec_ratio",
    "scalar_ratio": "scalar_ratio",
    "mte2_ratio": "mte2_ratio",
    "mte3_ratio": "mte3_ratio",
    "cycles": "total_cycles",
    "icache_miss_rate": "icache_miss_rate",
}
REQUIRED = {
    "Device_id", "OP Type", "Task Type", "Task Start Time(us)", "Block Num",
    "Input Shapes", "Output Shapes", "Input Data Types", "Output Data Types",
    *METRICS.values(),
}


def metric(name, text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {name}")
    if name.endswith(("_ratio", "_rate")) and value > 1:
        raise ValueError(f"{name} exceeds one")
    if name in ("task_us", "core_us", "cycles", "mte2_us", "mte3_us") and value == 0:
        raise ValueError(f"zero {name}")
    return value


def summarize(path, device, warmup, repeats, sizes):
    if device < 0 or warmup < 0 or repeats < 1:
        raise ValueError("device and warmup must be nonnegative and repeats must be positive")
    if not sizes or min(sizes) < 1 or len(set(sizes)) != len(sizes):
        raise ValueError("sizes must be distinct positive integers")

    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames or []
    if len(set(fields)) != len(fields) or not REQUIRED.issubset(fields):
        raise ValueError("duplicate or missing op_summary columns")

    cases = []
    previous = Decimal(-1)
    for size in sizes:
        shape = f"{size},1,1,1"
        expected = {
            "Device_id": str(device), "OP Type": "AddExample", "Task Type": "AI_CORE",
            "Input Shapes": f"{shape};{shape}", "Output Shapes": shape,
            "Input Data Types": "FLOAT;FLOAT", "Output Data Types": "FLOAT",
        }
        blocks = None
        values = {name: [] for name in METRICS}
        for index in range(warmup + repeats):
            row = next(reader, None)
            if row is None:
                raise ValueError(f"missing task {index + 1} for N={size}")
            if None in row or None in row.values():
                raise ValueError(f"wrong column count on line {reader.line_num}")
            for field, wanted in expected.items():
                actual = row[field].strip()
                # Some msprof exports retain one pair of quotes inside the CSV field.
                if field.endswith("Shapes") and actual.startswith('"') and actual.endswith('"'):
                    actual = actual[1:-1]
                if actual != wanted:
                    raise ValueError(f"unexpected {field} on line {reader.line_num} for N={size}")
            # Epoch microseconds can have sub-microsecond precision beyond binary64.
            start = Decimal(row["Task Start Time(us)"].strip())
            if not start.is_finite() or start < 0 or start <= previous:
                raise ValueError(f"invalid task start time on line {reader.line_num}")
            previous = start
            count = int(row["Block Num"])
            if count <= 0 or (blocks is not None and count != blocks):
                raise ValueError(f"invalid or inconsistent block count for N={size}")
            blocks = count
            for name, column in METRICS.items():
                value = metric(name, row[column])
                if index >= warmup:
                    values[name].append(value)
        medians = {name: round(statistics.median(series), 6) for name, series in values.items()}
        cases.append(dict(N=size, blocks=blocks, samples=repeats, warmup_omitted=warmup, **medians))

    if next(reader, None) is not None:
        raise ValueError("extra task after the requested sizes")
    return dict(device=device, operator="AddExample", group="PipeUtilization",
                csv_sha256=digest, marker=f"PMU-{digest[:12]}",
                applied_statistic="median", cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--csv", type=Path, required=True, help="msprof op_summary CSV")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES, help="N in capture order")
    args = parser.parse_args()
    try:
        result = summarize(args.csv, args.device, args.warmup, args.repeats, args.sizes)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, InvalidOperation, csv.Error) as error:
        parser.error(f"cannot summarize capture: {error}")


if __name__ == "__main__":
    main()

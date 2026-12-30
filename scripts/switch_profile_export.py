"""Verify one bound profiler export before projecting local identities to global ranks."""

from bisect import bisect_right
import csv

import switch_profile as profile
from switch_trial import require

ms = profile.ms


def validate(path, *, device, local_rank, windows):
    """Keep local rank and device distinct. Never clip a task across synchronized steps."""
    starts = [w["start_ns"] for w in windows]
    ends = [w["end_ns"] for w in windows]
    require(
        starts
        and all(a < b for a, b in zip(starts, ends))
        and all(a <= b for a, b in zip(ends, starts[1:])),
        "invalid worker export windows",
    )
    observed = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows, [])
        names = [ms.key(name) for name in header]
        identities = {
            "deviceid": device,
            "device": device,
            "rankid": local_rank,
            "rank": local_rank,
        }
        columns = [(i, identities[n]) for i, n in enumerate(names) if n in identities]
        require(
            columns and all(names.count(n) <= 1 for n in identities), "ambiguous worker identity"
        )
        h = ms.headers(iter([header]))
        kind = ms.field(h, "kerneltype", "tasktype", "type", required=True)
        name = ms.field(h, "kernelname", "opname", "taskname", "name", required=True)
        op = ms.field(h, "optype")
        start = ms.time_field(h, "taskstart", "taskstarttime", "starttime", "start", required=True)
        duration = ms.time_field(h, "tasktime", "taskduration", "duration")
        stop = ms.time_field(h, "taskstop", "taskendtime", "endtime", "end")
        require(duration or stop, "missing worker task duration")
        for row in rows:
            if not row:
                continue
            require(
                len(row) == len(header)
                and all(ms.integer(row[i]) == expected for i, expected in columns),
                "wrong worker rank, device or malformed export",
            )
            family, _ = ms.classify(row[name], row[kind], row[op] if op is not None else "")
            if family == "skip":
                continue
            interval = profile._interval(row, start, duration, stop)
            require(interval is not None and interval[0] <= interval[1], "untimed worker task")
            a, b = interval
            i = bisect_right(ends, a)
            if a == b or i == len(ends) or b <= starts[i]:
                # Exporter overhead outside the synchronized calls is not model work.
                continue
            require(starts[i] <= a < b <= ends[i], "device task crosses a synchronized step")
            observed.add(i)
    require(len(observed) == len(windows), "no device task inside profiling window")

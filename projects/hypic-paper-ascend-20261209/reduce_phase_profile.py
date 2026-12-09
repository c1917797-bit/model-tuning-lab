"""Reduce instrumented CPU wall times; nested categories are not additive."""

from collections import defaultdict
import json
from pathlib import Path
import sys


def reduce(root):
    reports = []
    for path in sorted(root.glob("phase-*.jsonl")):
        arms = {}
        incomplete = 0
        for line in path.read_text().splitlines():
            try:
                frame = json.loads(line)
            except json.JSONDecodeError:
                incomplete += 1
                continue
            names = list(frame["scheduled_tokens"])
            arm = next((name for name in ("native", "candidate")
                        if names and all(f"screen-{name}-" in req_id for req_id in names)), None)
            if arm is None:
                continue
            report = arms.setdefault(arm, {"frames": 0, "large_frames": 0, "forward_cpu_seconds": 0,
                                          "large_forward_cpu_seconds": 0, "events": defaultdict(lambda: [0, 0.0])})
            report["frames"] += 1
            report["forward_cpu_seconds"] += frame["forward_cpu_seconds"]
            large = sum(frame["scheduled_tokens"].values()) > 1000
            if large:
                report["large_frames"] += 1
                report["large_forward_cpu_seconds"] += frame["forward_cpu_seconds"]
            for event in frame["events"]:
                total = report["events"][event["category"]]
                total[0] += 1
                total[1] += event["cpu_wall_seconds"]
        for report in arms.values():
            report["events"] = {key: {"calls": value[0], "cpu_seconds": value[1],
                                      "mean_cpu_ms": 1000 * value[1] / value[0]}
                                for key, value in sorted(report["events"].items())}
        reports.append({"path": str(path), "incomplete_lines": incomplete, "arms": arms})
    return {"scope": "instrumented CPU wall including device waits; parent/child categories overlap",
            "ranks": reports}


if __name__ == "__main__":
    print(json.dumps(reduce(Path(sys.argv[1])), indent=2))


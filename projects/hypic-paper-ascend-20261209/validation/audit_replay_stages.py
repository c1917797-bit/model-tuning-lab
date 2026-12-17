"""Break down the measured wall time. No counterfactual is a paired speed result."""
import json
from pathlib import Path
import re
import statistics
import sys

import audit_hypic_34 as gate
import audit_replay_pairs as pairs


def full_steps(arm):
    path = Path(arm["root"])/"server.stdout"
    timings = re.findall(
        r"Iteration\((\d+)\): 0 context requests, 0 context tokens, 32 generation requests, "
        r"64 generation tokens, iteration elapsed time: ([0-9.]+) ms", path.read_text())
    first, last = arm["budget"]["first"], arm["budget"]["last"]
    data = [float(ms) for index, ms in timings if first <= int(index) <= last]
    full = arm["budget"]["stages"]["K1_full"]
    gate.require(len(data) == full["steps"] and abs(sum(data)/1000 - full["seconds"]) < .00001,
                 "full step count or time drift")
    gate.require(len(data) >= 6, "no steady steps")
    return dict(first_four_ms=sum(data[:4]), fifth_ms=data[4], rest_median_ms=statistics.median(data[5:]),
                rest_steps=len(data)-5, rest_total_ms=sum(data[5:]), log_sha256=gate.sha(path.read_bytes()))


def explain(a, b):
    base, replay = a["budget"], b["budget"]
    seconds = {name:base["stages"][name]["seconds"] - replay["stages"][name]["seconds"]
               for name in ("context", "K1_full", "other_decode")}
    seconds["unassigned"] = base["unassigned_s"] - replay["unassigned_s"]
    delta = base["wall_s"] - replay["wall_s"]
    gate.require(abs(sum(seconds.values())-delta) < 1e-5, "inconsistent residual")
    return dict(native=full_steps(a), replay=full_steps(b), saved_s=seconds,
                native_wall_s=base["wall_s"], replay_wall_s=replay["wall_s"],
                saved_wall_s=delta, additional_seconds_to_15pct=replay["wall_s"]-base["wall_s"]/1.15)


def report(manifest, inputs, tools):
    checked = pairs.audit(manifest, inputs, tools)
    arms = checked["arms"]
    return dict(manifest_sha256=checked["manifest_sha256"],
                description="Fifth qualifying step includes capture and normal work. Residual time is unassigned.",
                rounds=[explain(arms[f"A{i}"], arms[f"B{i}"]) for i in (1, 2, 3)])


if __name__ == "__main__":
    print(json.dumps(report(*map(Path,sys.argv[1:])), indent=2, allow_nan=False))

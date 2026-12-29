"""Two-checkpoint transfer under one native MAIN single-device allocation.

No weight download, checkout changes or external serving. The control is the
same sequence with one fence per projection. Never service metrics.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

from switch_planner import search, transfer
from switch_projection import REPEATS, WARMUP, SEED, run


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def script_id(name):
    return hashlib.sha256(Path(__file__).with_name(name).read_bytes().replace(
        b"\r\n", b"\n")).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def verify_run(record, model, rows, binding):
    env = record["environment"]
    proof = env["npu_smi"]
    card = env["physical"]
    require(record["schema"] == "switch-projection/v2" and record["knob"] == "barriers"
            and record["plan_sha256"] == binding
            and record["source_sha256"] == script_id("switch_projection.py")
            and record["config_sha256"] == model["config_sha256"]
            and record["index_sha256"] == model["index_sha256"]
            and record["weight_shape"] == [2048, 5120]
            and set(record["weight_sha256"]) == {"k_proj", "v_proj"}
            and all(len(k) == 64 for k in record["weight_sha256"].values())
            and record["start_ns"] < record["end_ns"], "wrong input or runner")
    require(env["logical"] == 0 and env["visible_count"] == 1
            and card in (2, 3, 4, 5) and env["ASCEND_RT_VISIBLE_DEVICES"] == str(card-2)
            and proof["pid"] == env["pid"] and proof["card"] == card
            and proof["soc"] == "910B4", "missing physical proof")
    order = [64] + rows
    require(record["orders"] == [order if i % 2 == 0 else order[::-1] for i in range(REPEATS)]
            and record["seed"] == SEED and record["warmup"] == WARMUP
            and record["repeats"] == REPEATS and set(record["results"]) == set(map(str, order)),
            "incomplete or unmatched treatment")
    for item in record["results"].values():
        times = item["timing_ms"]
        require(len(times) == REPEATS and all(math.isfinite(x) and x > 0 for x in times)
                and statistics.median(times) == item["median_ms"]
                and item["projected_rows_per_second"] == 4096000/item["median_ms"]
                and type(item["correctness"]) is bool and math.isfinite(item["max_abs"])
                and item["max_abs"] >= 0 and (not item["correctness"] or item["max_abs"] == 0),
                "bad measurement")
    require(record["results"]["64"]["correctness"], "invalid numerical reference")


def metrics(record, row):
    base = record["results"]["64"]
    test = record["results"][str(row)]
    gain = base["median_ms"]/test["median_ms"] - 1
    tail = 1 - max(test["timing_ms"])/max(base["timing_ms"])
    return [gain, tail, 0.1 if test["correctness"] else -1.0]


def rank(source, pool, seen, *, remaining=2):
    # The second coordinate separates the two checkpoints. Refit on actual
    # target observations. Failed byte comparisons never qualify for migration.
    x, y = [], []
    for row in pool:
        x.append([math.log2(row)/2, 0])
        y.append(metrics(source, row))
    for row, point in seen.items():
        x.append([math.log2(row)/2, 1])
        y.append(point)
    left = [r for r in pool if r not in seen and source["results"][str(r)]["correctness"]]
    if not left:
        return []
    scores = search(x, y, [[math.log2(row)/2, 1] for row in left])
    for s in scores:
        s["rows"] = left[s["index"]]
    # Calibrate the old strategy curve against the measured target residuals.
    # Prefer higher calibrated benefit only among indistinguishable probabilities.
    for s in scores:
        s["expected_gain"] = calibrate(source, seen, s["rows"])["posterior"]
    metric = "two" if remaining >= 2 and len(left) > 1 else "one"
    return sorted(scores, key=lambda s: (round(s[metric], 2), s["expected_gain"]), reverse=True)


def calibrate(source, seen, row):
    def features(r):
        return [1, math.log2(r)/6, metrics(source, r)[0]]

    history = [(features(r), metrics(source, r)[0]) for r in (32, 16, 8, 4, 2, 1)
               if source["results"][str(r)]["correctness"]]
    history += [(features(r), point[0]) for r, point in seen.items()
                if r != row and point[2] > 0]
    return transfer(history, features(row), [seen[row][0]] if row in seen else [], .1, 0)


def replay(plan, receipt, runner=None):
    """Reuse the same decision code on host and target. Validate before learning."""
    binding = digest(plan)
    require(receipt["plan_sha256"] == binding and plan["mode"] == "projection"
            and plan["scripts"] == {p: script_id(p) for p in
                                     ("switch_projection.py", "switch_trial.py", "switch_planner.py")},
            "stale or foreign plan")
    pool = plan["rows"]
    source = receipt["source"]
    verify_run(source, plan["source"], pool, binding)
    seen, feedback, ids = {}, [], {source["run_id"]}
    end = source["end_ns"]
    for i in range(plan["budget"]):
        scores = rank(source, pool, seen, remaining=plan["budget"]-i)
        if not scores:
            break
        row = scores[0]["rows"]
        if runner is not None:
            receipt["targets"].append(runner([row], binding))
        require(i < len(receipt["targets"]), "missing selected trial")
        target = receipt["targets"][i]
        verify_run(target, plan["target"], [row], binding)
        require(target["environment"] == source["environment"] and target["run_id"] not in ids
                and target["start_ns"] >= end and target["weight_sha256"] != source["weight_sha256"],
                "drift, duplicate, or unchanged weights")
        if i:
            require(target["weight_sha256"] == receipt["targets"][0]["weight_sha256"],
                    "target weights changed")
        ids.add(target["run_id"])
        end = target["end_ns"]
        values = metrics(target, row)
        seen[row] = values
        # A failed numerical check never contributes a positive migration signal.
        update = None
        if values[2] > 0:
            update = calibrate(source, seen, row)
            if min(values) < 0:
                update["route"] = "review"
        feedback.append(dict(barriers=row, one=scores[0]["one"], two=scores[0]["two"],
                             source_gain=metrics(source, row)[0], target_gain=values[0],
                             tail_margin=values[1], byte_match=values[2] > 0,
                             migration=update, run_digest=digest(target),
                             decision="screen_pass" if min(values) >= 0 else "rejected"))
        if values[2] < 0:
            break
    require(len(receipt["targets"]) == len(feedback), "unscheduled trials")
    return dict(feedback=feedback, deployment_permitted=False,
                excluded=[r for r in pool if not source["results"][str(r)]["correctness"]],
                remaining=[s["rows"] for s in rank(source, pool, seen)] if feedback
                and feedback[-1]["byte_match"] else [])


def execute(plan, source, target, out):
    binding = digest(plan)
    require(plan["mode"] == "projection" and plan["knob"] == "barriers"
            and "reuse-kv" in plan["cover"]["selected"] and plan["rows"] == [32, 16, 8, 4, 2, 1]
            and plan["budget"] in (1, 2) and plan["scripts"] == {p: script_id(p) for p in
            ("switch_projection.py", "switch_trial.py", "switch_planner.py")}, "unsupported plan")
    for name, folder in (("source", source), ("target", target)):
        for file, key in (("config.json", "config_sha256"),
                          ("model.safetensors.index.json", "index_sha256")):
            require(hashlib.sha256((Path(folder)/file).read_bytes()).hexdigest() == plan[name][key],
                    "wrong checkpoint")
    receipt = dict(plan_sha256=binding, targets=[], started_ns=time.time_ns())
    with Path(out).open("x", encoding="utf-8") as f:
        try:
            receipt["source"] = run(source, plan["rows"], binding)
            decision = replay(plan, receipt, lambda rows, pin: run(target, rows, pin))
            receipt["decision"] = decision
        finally:
            json.dump(receipt, f, allow_nan=False)
    print(json.dumps(decision, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan", type=Path)
    cli.add_argument("source")
    cli.add_argument("target")
    cli.add_argument("out")
    opts = cli.parse_args()
    execute(json.loads(opts.plan.read_text(encoding="utf-8-sig")), opts.source, opts.target, opts.out)

"""Independently replay CPU decisions from a private history, without loading model weights."""

import argparse
import json
from pathlib import Path

import switch_pair_auto as app
from switch_trial import digest, require, script_id

VETO = {"quality_veto", "review_truncation", "answer_mismatch", "review_previous_failure"}


def _replay(tuning, ctx, history):
    # Reconstruct the measurement order, including reversed warm/measured pairs.
    samples = []
    baseline = dict(threads=ctx["threads"], optimized=False)
    for i, trial in enumerate(tuning["history_entry"]["trials"]):
        for j, pair in enumerate(trial["rounds"]):
            both = [(baseline, pair["native"]), (trial["config"], pair["candidate"])]
            samples.extend(reversed(both) if (i + j) % 2 else both)
    samples.reverse()

    def measure(config):
        require(samples, "missing paired CPU measurement")
        expected, point = samples.pop()
        require(digest(config) == digest(expected), "CPU selection order drift")
        return point

    rebuilt = app.tune.optimize(
        measure,
        max_threads=ctx["threads"],
        short=ctx["short"],
        context_sha256=digest(ctx),
        history=list(app._priors(history)),
    )
    require(not samples and digest(rebuilt) == digest(tuning), "CPU search result drift")
    return rebuilt


def _stopped(stop, count):
    require(
        type(stop["requests"]) is int
        and stop["requests"] == count
        and type(stop["natural_stops"]) is int
        and 0 <= stop["natural_stops"] <= count,
        "different CPU stop count",
    )
    return count == stop["natural_stops"]


def _decision(row, history):
    ctx = row["context"]
    require(
        row["schema"] == "switch-auto-pair/v1"
        and row["scope"] == "cpu_diagnostic"
        and all(
            row[k] is False
            for k in (
                "device_requested",
                "deployment_permitted",
                "performance_evidence",
                "quality_evidence",
                "service_training",
            )
        )
        and digest(row["jobs"]) == ctx["job_sha256"]
        and row["jobs"]["capacity"]["screen_sha256"] == digest(row["capacity"]),
        "changed CPU scope, job or capacity screen",
    )
    if row["jobs"]["status"] != "ready_for_local_diagnostic":
        require("tuning" not in row and "answers" not in row, "unprepared models")
        return row["jobs"]["status"]
    if history and history[-1]["record"]["action"] in VETO:
        require("tuning" not in row and "answers" not in row, "rerun despite veto")
        return "review_previous_failure"
    if row["action"] == "incomplete":
        require(row.get("error"), "missing failure")
        return "incomplete"
    for side in ("source", "target"):
        case = row["jobs"]["cases"]["old" if side == "source" else "new"]
        require(
            row["models"][side]["weights_sha256"] == case["checkpoint"]["weights_sha256"],
            "wrong model",
        )
    panel = row["quality"]
    require(panel["suite_sha256"] == ctx["suite_sha256"], "different labelled suite")
    count = panel["questions"] * panel["repetitions"]
    stopped = [_stopped(row["stops"][arm], count) for arm in app.quality.ARMS]
    if not panel["passed"] or not all(stopped):
        require("tuning" not in row and "business" not in row, "measured despite quality veto")
        app.tune._sample(row["diagnosis"], None)
        return "quality_veto" if not panel["passed"] else "review_truncation"
    t = _replay(row["tuning"], ctx, history)
    action = t["action"]
    if action in VETO:
        return action
    cfg = t["selected"]
    if t["performance_pass"] and (cfg["threads"] != ctx["threads"] or not cfg["optimized"]):
        proof = row["confirmation"]
        checked = app.quality.compare(dict(row["answers"], new_optimized=proof["answer"]))
        if not checked["passed"] or not _stopped(proof["stops"], count):
            return "quality_veto"
    require(("business" in row) == ctx["business"], "different fixed-batch protocol")
    if ctx["business"]:
        settings = app._business_settings(t, ctx["threads"])
        for arm, setting in settings.items():
            setting = dict(setting, weights_sha256=row["jobs"]["arms"][arm]["model_sha256"])
            require(digest(setting) == digest(row["business_settings"][arm]), "different CPU arm")
        require(row["business"]["max_tokens"] == ctx["max_tokens"], "different generation cap")
        if not row["business"]["consistent_speedup"]:
            return "retain_native"
    return action


def review(directory, *, expect=None):
    folder = app.inventory._local(directory)
    seed = folder / "00000000.json"
    require(
        seed.is_file() and not seed.is_symlink() and not folder.is_symlink(),
        "need one CPU history directory",
    )
    ctx = json.loads(seed.read_bytes(), object_pairs_hook=app.checkpoint._unique)["record"][
        "context"
    ]
    require(
        folder.name == digest(ctx)
        and ctx["schema"] == "switch-auto-context/v1"
        and ctx["dataset_sha256"] == app.dataset.SHA256
        and ctx["scripts"] == {k: script_id("switch_" + k + ".py") for k in app.SCRIPTS},
        "different CPU history, scripts or workload",
    )
    records = app._records(folder, ctx)
    require(
        records and (expect is None or records[-1]["sha256"] == expect), "unexpected final receipt"
    )
    out = []
    for i, stored in enumerate(records):
        row = stored["record"]
        action = _decision(row, records[:i])
        require(action == row["action"], "CPU decision drift")
        report = app.summary(stored)
        report["profiles"] = (
            []
            if action == "incomplete"
            else [
                dict(config=r["config"], profiles=r["profiles"], margins=r["margins"])
                for r in row.get("tuning", {}).get("trials", [])
                if r.get("answer_match")
            ]
        )
        if action in ("quality_veto", "review_truncation") and row.get("diagnosis"):
            report["diagnosis"] = app.tune._profile([row["diagnosis"]])
        out.append(report)
    return dict(
        records=out, source_authenticated=False, model_reexecuted=False, deployment_permitted=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expect", help="independently retained last receipt SHA-256")
    args = parser.parse_args()
    try:
        print(json.dumps(review(**vars(args)), indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError, IndexError) as error:
        parser.error(type(error).__name__ + " during private CPU history review")


if __name__ == "__main__":
    main()

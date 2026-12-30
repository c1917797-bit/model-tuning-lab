"""Independently replay CPU decisions from a private history, without loading model weights."""

import argparse
import json
from pathlib import Path

import switch_pair_auto as app
from switch_trial import digest, require, script_id

VETO = {"quality_veto", "review_truncation", "answer_mismatch", "review_previous_failure"}


def _replay(tuning, ctx, history, neighbors=()):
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
        large=ctx.get("large", False),
        context_sha256=digest(ctx),
        history=list(app._priors(history)),
        neighbors=neighbors,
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
    neighbors = (
        app.memory.observations(ctx, row["jobs"], row["transfer"]) if ctx.get("cycle") else ()
    )
    t = _replay(row["tuning"], ctx, history, neighbors)
    action = t["action"]
    if action in VETO:
        return action
    cfg = t["selected"]
    if t["performance_pass"] and ctx.get("cycle"):
        if not app.plugin.check(row):
            return "quality_veto"
    elif t["performance_pass"] and (cfg["threads"] != ctx["threads"] or not cfg["optimized"]):
        proof = row["confirmation"]
        checked = app.quality.compare(dict(row["answers"], new_optimized=proof["answer"]))
        if not checked["passed"] or not _stopped(proof["stops"], count):
            return "quality_veto"
    require(("progress" in row) == ctx["business"], "different fixed-batch protocol")
    if ctx["business"]:
        settings = app._business_settings(t, ctx["threads"])
        if "batch_veto" in row:
            # _records has reconstructed the offending rows and verified the stop point.
            require(ctx.get("event_timeout_s"), "unexpected live CPU veto")
            return row["batch_veto"]["action"]
        require(set(row["progress"]) == set(settings), "missing CPU progress arm")
        for arm, setting in settings.items():
            setting = dict(setting, weights_sha256=row["jobs"]["arms"][arm]["model_sha256"])
            require(digest(setting) == digest(row["business_settings"][arm]), "different CPU arm")
            model = row["models"][row["jobs"]["arms"][arm]["side"]]
            metadata = {
                k: v
                for k, v in model.items()
                if k not in ("generations", "prefill_calls", "decode_calls")
            }
            require(
                digest([ctx, arm, setting, metadata]) == row["progress"][arm]["binding_sha256"],
                "different CPU batch binding",
            )
        status = app._business_action(row["progress"])
        if status != "complete":
            require("business" not in row and "raw_business" not in row, "partial business result")
            return status
        require(row["business"]["max_tokens"] == ctx["max_tokens"], "different generation cap")
        if not row["business"]["consistent_speedup"]:
            return "retain_native"
    elif "business" in row:
        raise ValueError("unexpected fixed batches")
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


def batch_progress(directory, *, expect=None):
    """Read an arm's published groups without invoking the generator or creating files."""
    folder = app.inventory._local(directory)
    require(folder.is_dir() and not folder.is_symlink(), "expected local CPU progress folder")
    header, _ = app.workload._read(folder / "00000000.json")
    result = app.workload.resume(
        header["arm"],
        None,
        folder,
        binding_sha256=header["binding_sha256"],
        max_tokens=header["max_tokens"],
        max_calls=0,
        expected_sha256=expect,
        event_timeout_s=header.get("event_timeout_s"),
    )
    # Keep stopped/empty totals and separate warmup from timed groups. Never
    # extrapolate incomplete groups into a full-workload throughput.
    batches = {b["batch"]: dict(b, sections={}) for b in result["batches"]}
    timings = {}
    pin = digest(header)
    for path in sorted(folder.glob("*.json"))[1:]:
        item, next_pin = app.workload._read(path)
        require(item["previous_sha256"] == pin, "CPU prefix changed during inspection")
        pin = next_pin
        if item["error_type"] is not None:
            continue
        batch = batches[item["batch"]]
        key = ("warmup_" if item["round"] == 0 else "measured_") + item["section"]
        part = batch["sections"].setdefault(
            key,
            dict(
                groups=0,
                slots=0,
                stopped=0,
                empty=0,
                output_tokens=0,
                wall_ns=0,
                groups_with_first=0,
                observed_wall_ns=0,
                all_first_ns=0,
                post_first_ns=0,
                post_first_share=None,
            ),
        )
        observation = item["measurement"]
        rows = observation["rows"]
        if "events" in observation:
            samples = timings.setdefault(
                (item["batch"], key), dict(ttft_ms=[], tpot_ms=[], e2e_ms=[])
            )
            for r, e in zip(rows, observation["events"]):
                samples["e2e_ms"].append(e["end_ns"] / 1e6)
                if r["token_count"]:
                    samples["ttft_ms"].append(r["first_ns"] / 1e6)
                if r["token_count"] > 1:
                    samples["tpot_ms"].append(
                        (e["last_ns"] - r["first_ns"]) / (r["token_count"] - 1) / 1e6
                    )
        part["groups"] += 1
        part["slots"] += len(rows)
        part["output_tokens"] += sum(r["token_count"] for r in rows)
        part["stopped"] += sum(r["stop"] for r in rows)
        part["empty"] += sum(r["empty"] for r in rows)
        part["wall_ns"] += observation["wall_ns"]
        # Split each group once, at the last slot's first token. Never turn
        # a first-step timestamp from an immediate stop into an observed TTFT.
        if all(r["token_count"] for r in rows):
            part["groups_with_first"] += 1
            part["observed_wall_ns"] += observation["wall_ns"]
            part["all_first_ns"] += max(r["first_ns"] for r in rows)
            part["post_first_ns"] = part["observed_wall_ns"] - part["all_first_ns"]
            part["post_first_share"] = part["post_first_ns"] / part["observed_wall_ns"]
    require(pin == result["progress_sha256"], "CPU progress changed during inspection")
    for (width, key), samples in timings.items():
        batches[width]["sections"][key]["live"] = {
            k: app.workload._distribution(v) for k, v in samples.items()
        }
    result.pop("record")
    result.pop("attempts")
    return dict(
        result, batches=list(batches.values()), source_authenticated=False, model_reexecuted=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--batch-progress",
        action="store_true",
        help="inspect one arm's checkpoint directory, even before a receipt exists",
    )
    parser.add_argument("--expect", help="independently retained last receipt SHA-256")
    args = parser.parse_args()
    try:
        inspect = batch_progress if args.batch_progress else review
        print(json.dumps(inspect(args.directory, expect=args.expect), indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError, IndexError) as error:
        parser.error(type(error).__name__ + " during private CPU history review")


if __name__ == "__main__":
    main()

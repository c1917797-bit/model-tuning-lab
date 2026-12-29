"""Use one verified CPU comparison to choose a native diagnostic. No service promotion."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import switch_gdn_profile as gdn
import switch_hybrid_study as study
import task_cost
from switch_adaptation import _load
from switch_qwen_cpu import _write
from switch_trial import digest, require, script_id

RATE = "output_tokens_per_second"
FIRST = "first_token_ms"
DECODE = "mean_decode_interval_ms"
PHASES = ("prefill", "decode")


def _diagnostic(row):
    require(
        row["scope"] == "offline"
        and row["synthetic"] is True
        and row["state_gate"] == "passed"
        and row["rollback"] is True
        and row["service_evidence"]
        is row["device_requested"]
        is row["deployment_permitted"]
        is False
        and row["decision"] == "diagnostic_only"
        and row["protocol"]["device"] == "cpu",
        "expected the isolated CPU state, rollback and scope gates",
    )


def compare(report):
    """Use only the six measured pairs; never infer confidence from profiling windows."""
    _diagnostic(report)
    protocol = report["protocol"]
    require(
        protocol["schema"] == "switch-hybrid-study/v1" and protocol["rounds"] == study.ROUNDS,
        "wrong timing protocol",
    )
    evidence = {}
    for key in (RATE, FIRST, DECODE):
        metric = report["timing"][key]
        d = metric["paired_relative_changes"]
        require(
            len(d) == study.ROUNDS["timing"]
            and all(type(x) in (float, int) and math.isfinite(x) and x > -1 for x in d)
            and median(d) == metric["median_paired_change"],
            "invalid paired deltas",
        )
        evidence[key] = dict(
            median=median(d),
            native_first=median(d[::2]),
            patch_first=median(d[1::2]),
            slower=sum(x < 0 if key == RATE else x > 0 for x in d),
        )
    # A balanced sign check is a scheduling heuristic, not a significance test.
    orders = ("native_first", "patch_first")
    if all(evidence[RATE][k] < 0 for k in orders):
        reason = "lower_throughput_in_both_orders"
    elif not all(evidence[RATE][k] > 0 for k in orders):
        reason = "inconsistent_or_flat_throughput"
    elif any(evidence[m][k] > 0 for m in (FIRST, DECODE) for k in orders):
        reason = "latency_tradeoff"
    else:
        reason = "independent_review_required"

    phases = {}
    for phase in PHASES:
        arms = report["profile"][phase]
        native = arms["native"]
        name = native["dominant_tracked"]
        maximum = native["groups"][name]["exclusive_ns"]
        tied = sum(row["exclusive_ns"] == maximum for row in native["groups"].values()) != 1
        phases[phase] = dict(
            native=name,
            patched=arms["patched"]["dominant_tracked"],
            changed=arms["dominant_changed"],
            unresolved=tied or native["unattributed_ns"] >= maximum,
            native_share=native["groups"][name]["share"],
        )
    focus = [p for p, v in phases.items() if not v["unresolved"] and v["native"] == "gdn"]
    action = (
        "review_candidate"
        if reason == "independent_review_required"
        else "profile_native_gdn"
        if focus
        else "review_native_profile"
    )
    return dict(
        schema="switch-cpu-feedback/v1",
        scope="offline",
        synthetic=True,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
        subject_sha256=digest(protocol),
        operator_sha256=protocol["operator_sha256"],
        comparison_sha256=digest(report),
        raw_sha256=report["raw_sha256"],
        timing=evidence,
        reason=reason,
        phases=phases,
        focus=focus,
        action=action,
        control="native",
        operator_enabled=False,
        repeat_identical_comparison=False,
    )


def inspect_hotspots(feedback, profile):
    """Never multiply shares across two independent, instrumented CPU executions."""
    _diagnostic(profile)
    require(
        feedback["action"] == "profile_native_gdn" and profile["protocol"]["native_only"] is True,
        "GDN capture not requested",
    )
    targets = {}
    for phase in feedback["focus"]:
        row = profile["profile"][phase]
        leader = row["dominant_tracked"]
        item = row["groups"][leader]
        tied = sum(r["exclusive_ns"] == item["exclusive_ns"] for r in row["groups"].values()) != 1
        if row["unattributed_ns"] >= item["exclusive_ns"] or tied:
            action = "inspect_unattributed_or_tied_time"
        elif leader == gdn.CHUNK and item.get("inferred_padding_tokens", 0) > 0:
            action = "compare_lengths_around_chunk_boundary"
        elif leader in (gdn.RECURRENT, gdn.CHUNK):
            action = "inspect_delta_rule_state_updates"
        elif leader in (gdn.UPDATE, "conv1d"):
            action = "inspect_convolution_history"
        elif leader == "norm":
            action = "review_native_norm_without_repeating_patch"
        else:
            action = "inspect_projection_or_layout"
        targets[phase] = dict(
            next_action=action,
            largest_tracked=leader,
            within_gdn=item,
            unattributed_share=row["unattributed_share"],
            source=profile["protocol"]["source_file"],
        )
    return targets


def _cost(folder, event, *args):
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).with_name("task_cost.py")),
            str(folder / "cost.jsonl"),
            event,
            *map(str, args),
        ],
        check=True,
        stdout=subprocess.PIPE,
    )


def run(probe, *, out=None, replay=None, prior=None):
    """An existing work directory is always re-audited, never used for a second measurement."""
    require((out is None) != (replay is None), "choose output or replay")
    root = Path(probe).resolve()
    target = Path(out if out is not None else replay)
    folder = target.resolve()
    require(
        not target.is_symlink() and root != folder and root not in folder.parents,
        "separate feedback directory required",
    )
    old = replay is not None or folder.exists()
    external = prior is not None
    source = Path(prior).resolve() if external else folder / "study"
    if external:
        require(
            folder != source and source not in folder.parents and folder not in source.parents,
            "keep existing study separate",
        )
    # Verify the inputs before starting a new task. Fail closed on partial previous runs.
    if old:
        saved = _load(folder, "report.json")
        require(saved["existing_study"] is external, "different comparison source")
    else:
        study._source(root)
        folder.mkdir(exist_ok=False)
        _cost(
            folder, "start", "--workload", root / "case.json", "--skill", Path(__file__).resolve()
        )
    try:
        timing = study.run(root, replay=source) if old or external else study.run(root, out=source)
        feedback = compare(timing)
        if old:
            require(digest(_load(folder, "feedback.json")) == digest(feedback), "feedback drift")
        else:
            if external:
                _cost(folder, "baseline_reused")
            _write(folder / "feedback.json", feedback)
        report = dict(
            schema="switch-improve/v1",
            existing_study=external,
            scripts={
                s: script_id(s + ".py")
                for s in ("switch_improve", "switch_hybrid_study", "switch_gdn_profile")
            },
            feedback=feedback,
            targets={},
            scope="offline",
            synthetic=True,
            device_requested=False,
            deployment_permitted=False,
            service_evidence=False,
        )
        if feedback["action"] == "profile_native_gdn":
            path = folder / "gdn"
            data = gdn.run(root, replay=path) if old else gdn.run(root, out=path)
            proto = data["protocol"]
            require(
                proto["schema"] == "switch-gdn-profile/v1"
                and all(
                    digest(proto[k]) == digest(v)
                    for k, v in timing["protocol"].items()
                    if k not in ("schema", "rounds", "warmups_per_arm")
                ),
                "different GDN probe or framework",
            )
            report.update(targets=inspect_hotspots(feedback, data), profile_sha256=digest(data))
        else:
            require(not (folder / "gdn").exists(), "unscheduled GDN evidence")
        if old:
            require(digest(saved) == digest(report), "changed feedback decision or script")
        else:
            _write(folder / "report.json", report)
    except Exception as exc:
        if not old:
            _write(
                folder / "failed.json", dict(error=type(exc).__name__, deployment_permitted=False)
            )
            _cost(folder, "not-first-pass", "--evidence", folder / "failed.json")
        raise
    if not old:
        _cost(folder, "first-pass", "--evidence", folder / "report.json")
    journal = task_cost.read(folder / "cost.jsonl")
    expected = ["start"] + (["baseline_reused"] if external else []) + ["first-pass"]
    require([r["event"] for r in journal] == expected, "incomplete or unexpected cost events")
    costs = task_cost.measure(journal)
    require(
        costs["skill_sha256"] == task_cost.digest(Path(__file__))
        and costs["workload_sha256"] == task_cost.digest(root / "case.json")
        and costs["evidence_sha256"] == task_cost.digest(folder / "report.json"),
        "task journal does not bind this decision",
    )
    return dict(report, replayed=old)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", type=Path, required=True)
    cli.add_argument(
        "--study", dest="prior", type=Path, help="reuse a raw paired study with its report"
    )
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path)
    args = cli.parse_args(argv)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        HF_HUB_DISABLE_TELEMETRY="1",
        USE_TF="0",
        USE_FLAX="0",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    print(json.dumps(run(**vars(args)), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

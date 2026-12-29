"""Run only CPU diagnostics justified by a verified phase-specific comparison."""

import argparse
import json
import os
from pathlib import Path

import switch_improve as feedback
import task_cost
from switch_adaptation import _load
from switch_qwen_cpu import _write
from switch_trial import digest, require, script_id

# The decision text is evidence, never a command or a module name.
ROUTES = {
    ("prefill", "compare_lengths_around_chunk_boundary"): "lengths",
    ("decode", "inspect_convolution_history"): "convolution",
}


def _summarize(name, result):
    require(
        result["scope"] == "offline"
        and result["synthetic"] is True
        and result["device_requested"]
        is result["deployment_permitted"]
        is result["service_evidence"]
        is False
        and result["state_gate"] == "passed",
        "invalid follow-up evidence",
    )
    if name == "lengths":
        require(result["rollback"] is True, "length profile did not restore native model")
        return dict(
            evidence_sha256=digest(result),
            boundary=result["boundary"],
            chunk_pair_median_ns={
                k: r["median_chunk_pair_ns"] for k, r in result["profile"].items()
            },
        )
    require(
        name == "convolution"
        and result["native_only"] is True
        and result["operator_enabled"] is False,
        "expected the native convolution control",
    )
    return dict(
        evidence_sha256=digest(result),
        calls=result["calls"],
        totals=result["totals"],
        max_abs_error=result["max_abs_error"],
    )


def _collect(name, probe, prior, base, path, old):
    if name == "lengths":
        from switch_gdn_lengths import run
    else:
        require(name == "convolution", "unknown diagnostic")
        from switch_conv_history import run
    mode = dict(replay=path) if old else dict(out=path)
    return _summarize(name, run(probe, study=prior, feedback=base, **mode))


def run(probe, *, out=None, replay=None, prior=None):
    decision = feedback.run(probe, out=out, replay=replay, prior=prior)
    base = Path(out if out is not None else replay).resolve()
    folder = base / "followup"
    require(not folder.is_symlink(), "unexpected follow-up link")
    old = replay is not None or folder.exists()
    # Ignore the invocation flag when binding the evidence. Keep model, settings,
    # package identity, per-phase measured inputs and all scope gates.
    origin = digest({k: v for k, v in decision.items() if k != "replayed"})
    plan = {
        phase: ROUTES.get((phase, r["next_action"])) for phase, r in decision["targets"].items()
    }
    report = dict(
        schema="switch-cpu-followup/v1",
        scope="offline",
        synthetic=True,
        feedback_sha256=origin,
        script_sha256=script_id("switch_followup.py"),
        completed={},
        needs_review=[],
        device_requested=False,
        deployment_permitted=False,
        service_evidence=False,
    )
    root = Path(probe).resolve()
    if old:
        saved = _load(folder, "report.json")
        require(
            saved["feedback_sha256"] == origin
            and saved["script_sha256"] == report["script_sha256"],
            "changed planning input or follow-up script",
        )
    else:
        folder.mkdir(exist_ok=False)
        feedback._cost(
            folder, "start", "--workload", root / "case.json", "--skill", Path(__file__).resolve()
        )
        feedback._cost(folder, "baseline_reused")
    try:
        # A diagnosis can schedule inspection only. Unimplemented actions and
        # weak evidence stay with the reviewer, never fall back to codegen.
        for phase, name in sorted(plan.items()):
            if name is None:
                report["needs_review"].append(phase)
                continue
            path = folder / name
            require(not path.is_symlink(), "unexpected diagnostic link")
            result = _collect(name, root, prior, base, path, old)
            report["completed"][phase] = dict(diagnostic=name, **result)
        scheduled = set(plan.values()) - {None}
        require(
            {p.name for p in folder.iterdir() if p.is_dir()} == scheduled,
            "unexpected or missing follow-up outputs",
        )
        if old:
            require(digest(report) == digest(saved), "changed follow-up report")
        else:
            _write(folder / "report.json", report)
    except Exception as exc:
        if not old:
            _write(
                folder / "failed.json", dict(error=type(exc).__name__, deployment_permitted=False)
            )
            feedback._cost(folder, "not-first-pass", "--evidence", folder / "failed.json")
        raise
    if not old:
        feedback._cost(folder, "first-pass", "--evidence", folder / "report.json")
    journal = task_cost.read(folder / "cost.jsonl")
    require(
        [r["event"] for r in journal] == ["start", "baseline_reused", "first-pass"],
        "incomplete follow-up journal",
    )
    costs = task_cost.measure(journal)
    require(
        costs["skill_sha256"] == task_cost.digest(Path(__file__))
        and costs["workload_sha256"] == task_cost.digest(root / "case.json")
        and costs["evidence_sha256"] == task_cost.digest(folder / "report.json"),
        "invalid follow-up journal",
    )
    return dict(decision, followup=report, feedback_replayed=decision["replayed"], replayed=old)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", type=Path, required=True)
    cli.add_argument(
        "--study", dest="prior", type=Path, help="reuse an earlier raw paired CPU comparison"
    )
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="measure once or audit the existing directory")
    mode.add_argument("--replay", type=Path, help="strictly re-evaluate saved evidence only")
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
    print(json.dumps(run(**vars(cli.parse_args(argv))), sort_keys=True, allow_nan=False))

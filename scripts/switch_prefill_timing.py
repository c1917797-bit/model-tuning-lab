"""Measure and replay paired latency on aligned tiny CPU prefill schedules."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

import switch_prefill_audit as audit
import switch_prefill_extend as extend
import switch_prefill_review as review
import switch_prefill_trial as trial
import task_cost
from switch_adaptation import _load
from switch_qwen_cpu import _write
from switch_trial import digest, require, script_id

MODES = (*trial.TIMING, trial.DIAGNOSTIC)
SCRIPTS = (
    "switch_prefill_timing",
    "switch_prefill_trial",
    "switch_prefill_audit",
    "switch_prefill_metrics",
    "switch_prefill_costs",
    "switch_prefill_extend",
    "switch_gdn_controls",
    "switch_tuning",
    *review.SCRIPTS,
)


def revision(commit=None):
    git = review.screen._git
    sha = git("rev-parse", "HEAD") if commit is None else commit
    require(type(sha) is str and re.fullmatch("[0-9a-f]{40}", sha), "invalid timing revision")
    paths = ["scripts/" + s + ".py" for s in SCRIPTS]
    require(
        set(git("ls-tree", "-r", "--name-only", sha, "--", *paths).splitlines()) == set(paths)
        and not git("diff", "--name-only", sha, "--", *paths),
        "commit timing sources before measuring",
    )
    return sha


def _plan(prior, bundle, extension, commit):
    review.qualify(prior)
    report = bundle["report"]
    source = report["plan"]
    require(
        source["probe_sha256"] == digest(prior)
        and source["commit"] == review.revision(source["commit"])
        and report["package"]["evidence_sha256"] == digest(source)
        and report["package"]["commit"] == source["commit"]
        and report["package"]["status"] == "partial-component"
        and digest(bundle["workers"]) == report["workers_sha256"]
        and digest(review._validate(prior, report["package"], bundle["workers"]))
        == digest(report["decision"])
        and extension["schema"] == "switch-prefill-extension/v1"
        and extension["scope"] == "tiny_qwen3_next_cpu"
        and extension["review_sha256"] == digest(report)
        and extension["weights_sha256"] == prior["weights_sha256"]
        and extension["script_sha256"] == script_id("switch_prefill_extend.py")
        and extension["synthetic"] is True
        and extension["device_requested"]
        is extension["deployment_permitted"]
        is extension["quality_accepted"]
        is extension["performance_evidence"]
        is False,
        "different prior or extension identity",
    )
    return dict(
        schema="switch-prefill-panel/v1",
        commit=revision(commit),
        scripts={s: script_id(s + ".py") for s in SCRIPTS},
        package=report["package"],
        review_sha256=digest(report),
        extension_sha256=digest(extension),
        weights_sha256=prior["weights_sha256"],
        skill_sha256=task_cost.digest(review.delivery.patch.SKILL / "SKILL.md"),
        inputs_sha256=extension["inputs_sha256"],
        cells=audit.eligible(extension),
        before=extension["choices"],
        square=[list(r) for r in trial.controls.SQUARE],
        processes=len(trial.TIMING),
        blocks=trial.BLOCKS,
        warmup=1,
        primary="total_ns",
        guard="last_ns",
        scope="tiny_qwen3_next_cpu",
        synthetic=True,
        device_requested=False,
    )


def _worker(root, stage, plan, mode):
    env = dict(os.environ, **review.screen.OFFLINE)
    for k in ("MST_GATE_PATCH_ENABLE", review.delivery.gdn.SWITCH, "PYTHONPATH", "PYTHONSTARTUP"):
        env.pop(k, None)
    env[review.delivery.SWITCH] = "1"
    cmd = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(review.screen.ROOT / "scripts/switch_prefill_trial.py"),
        str(root),
        str(stage),
        mode,
        digest(plan),
    ]
    result = subprocess.run(
        cmd, cwd=review.screen.ROOT, env=env, capture_output=True, encoding="utf-8", timeout=1200
    )
    if result.returncode:
        raise RuntimeError(f"CPU worker {mode} failed\n{result.stderr[-1800:]}")
    data = _load(root, mode + ".json")
    require(data["pid"] != os.getpid() and data["mode"] == mode, "expected independent CPU process")
    return data


def _envelope(plan, report, elapsed, host):
    require(type(elapsed) is int and elapsed > 0, "invalid wall cost")
    events = [
        dict(event="start", workload=plan["extension_sha256"], skill=plan["skill_sha256"], ns=0),
        dict(event="baseline_reused", ns=0),
        dict(event="not-first-pass", ns=elapsed, evidence=digest(report)),
    ]
    return dict(report=report, elapsed_ns=elapsed, cost=task_cost.measure(events), host=host)


def run(prior_file, review_dir, extension_file, *, out=None, replay=None, expect=None):
    start = time.monotonic_ns()
    require(
        (out is None) != (replay is None) and (replay or expect is None),
        "choose collection or replay",
    )
    old = replay is not None
    root = review.delivery.gdn._folder(replay if old else out)
    prior = _load(prior_file.parent.resolve(), prior_file.name)
    bundle = _load(review_dir.resolve(), "review.json")
    extension = _load(extension_file.parent.resolve(), extension_file.name)
    if old:
        recorded = bundle["report"]["package"]
        archive = review.delivery.verify(
            review_dir.resolve() / "delivery",
            commit=recorded["commit"],
            evidence_sha256=recorded["evidence_sha256"],
        )
        require(digest(archive) == digest(recorded), "changed archived package")
        require(
            {p.name for p in root.iterdir()}
            == {"plan.json", "result.json", *(m + ".json" for m in MODES)},
            "unexpected panel files",
        )
        saved = _load(root, "result.json")
        require(expect is None or digest(saved) == expect, "different receipt checksum")
        original = _load(root, "plan.json")
        plan = _plan(prior, bundle, extension, original["commit"])
        require(digest(original) == digest(plan), "different frozen plan")
        # No models, package activation, timing or arbitrary replay code on this path.
        workers = {mode: _load(root, mode + ".json") for mode in MODES}
        report = audit.summarize(plan, workers)
        require(
            digest(_envelope(plan, report, saved["elapsed_ns"], saved["host"])) == digest(saved),
            "different clock, process, profile or feedback evidence",
        )
        return saved
    require(not root.exists(), "use a fresh measurement directory")
    plan = _plan(prior, bundle, extension, None)
    root.mkdir(parents=True, exist_ok=False)
    _write(root / "plan.json", plan)
    # Re-run the fixed reference and all prefix comparisons before any timed calls.
    actual = extend.extend(prior_file, review_dir)
    require(digest(actual) == plan["extension_sha256"], "changed prefix alignment")
    workers = {}
    with tempfile.TemporaryDirectory() as work:
        stage = Path(work) / "delivery"
        shutil.copytree(review_dir / "delivery", stage)
        for mode in MODES:
            workers[mode] = _worker(root, stage, plan, mode)
    require(not stage.exists(), "private package not removed")
    report = audit.summarize(plan, workers)
    host = dict(
        system=platform.system(),
        machine=platform.machine(),
        python=platform.python_version(),
        torch=prior["torch"],
        transformers=prior["transformers"],
        threads=1,
    )
    result = _envelope(plan, report, time.monotonic_ns() - start, host)
    require(
        digest(_plan(prior, bundle, extension, plan["commit"])) == digest(plan),
        "code changed during panel",
    )
    _write(root / "result.json", result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", type=Path, required=True)
    cli.add_argument("--review", type=Path, required=True)
    cli.add_argument("--extension", type=Path, required=True)
    files = cli.add_mutually_exclusive_group(required=True)
    files.add_argument("--out", type=Path)
    files.add_argument("--replay", type=Path)
    cli.add_argument("--expect", help="Optional external result digest for archived replay")
    cli.add_argument("--choice", type=int, nargs=2, metavar=("BATCH", "LIMIT"))
    args = cli.parse_args()
    if args.choice and (args.choice[0] not in trial.BATCHES or args.choice[1] not in extend.LIMITS):
        cli.error("unknown batch or limit")
    result = run(
        args.probe,
        args.review,
        args.extension,
        out=args.out,
        replay=args.replay,
        expect=args.expect,
    )
    report = result["report"]
    data = dict(
        replayed=args.replay is not None,
        result_sha256=digest(result),
        scope=report["scope"],
        outcomes=report["outcomes"],
        pairs=report["pairs"],
        profiles=report["distinct_profiles"],
        service_evidence=False,
        deployment_permitted=False,
    )
    if args.choice:
        data["choice"] = next(
            c for c in report["choices"] if [c["batch"], c["limit"]] == args.choice
        )
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()

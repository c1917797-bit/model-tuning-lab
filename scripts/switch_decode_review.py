"""Independently replicate a frozen CPU shortlist across two greedy decode workloads."""

import argparse
from collections import defaultdict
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

import switch_decode_audit as audit
import switch_decode_trial as worker
import switch_prefill_followup as follow
import switch_prefill_timing as timing
import task_cost
from switch_adaptation import _load
from switch_prefill_review import delivery, screen
from switch_qwen_cpu import _write
from switch_trial import digest, require, script_id

SCRIPTS = (
    "switch_decode_review",
    "switch_decode_audit",
    "switch_decode_trial",
    "switch_decode_costs",
    "switch_decode_metrics",
    "switch_prefill_followup",
    "switch_query_rewrite",
    "switch_rewrite_metrics",
    "switch_rewrite_dataset",
    *timing.SCRIPTS,
)


def revision(commit=None):
    sha = screen._git("rev-parse", "HEAD") if commit is None else commit
    require(type(sha) is str and re.fullmatch("[0-9a-f]{40}", sha), "invalid decode revision")
    paths = ["scripts/" + s + ".py" for s in SCRIPTS]
    require(
        set(screen._git("ls-tree", "-r", "--name-only", sha, "--", *paths).splitlines())
        == set(paths)
        and not screen._git("diff", "--name-only", sha, "--", *paths),
        "commit decode sources before measuring",
    )
    return sha


def _plan(args, commit):
    stage = delivery.gdn._folder(args.timing)
    previous = timing.run(
        args.probe, args.review, args.extension, replay=stage, expect=args.timing_sha256
    )
    verified = follow.summarize(previous, args.timing_sha256)
    source = _load(stage, "plan.json")
    require(digest(source) == previous["report"]["plan_sha256"], "different prefill source")
    return dict(
        schema="switch-decode-panel/v1",
        commit=revision(commit),
        scripts={s: script_id(s + ".py") for s in SCRIPTS},
        timing_sha256=args.timing_sha256,
        followup_sha256=digest(verified),
        required_workload=verified["required_workload"],
        package=source["package"],
        weights_sha256=source["weights_sha256"],
        skill_sha256=source["skill_sha256"],
        inputs_sha256=digest(worker.subjects()),
        steps=worker.STEPS,
        prompt=16,
        cells=audit.cells(previous["report"], source, verified),
        square=[list(r) for r in worker.trial.controls.SQUARE],
        warmup=1,
        families=list(worker.FAMILIES),
        modes=list(worker.MODES),
        scope="tiny_qwen3_next_cpu",
        synthetic=True,
        device_requested=False,
    )


def _child(root, stage, plan, mode):
    env = dict(os.environ, **screen.OFFLINE)
    for k in ("MST_GATE_PATCH_ENABLE", delivery.gdn.SWITCH, "PYTHONPATH", "PYTHONSTARTUP"):
        env.pop(k, None)
    env[delivery.SWITCH] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(screen.ROOT / "scripts/switch_decode_trial.py"),
            str(root),
            str(stage),
            mode,
            digest(plan),
        ],
        cwd=screen.ROOT,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=1200,
    )
    if result.returncode:
        raise RuntimeError(f"CPU worker {mode} failed\n{result.stderr[-1800:]}")
    data = _load(root, mode + ".json")
    require(data["pid"] != os.getpid() and data["mode"] == mode, "expected independent CPU process")
    return data


def _result(plan, report, elapsed, host):
    require(type(elapsed) is int and elapsed > 0, "invalid CPU cost")
    cost = task_cost.measure(
        [
            dict(
                event="start",
                workload=digest([plan["inputs_sha256"], plan["cells"]]),
                skill=plan["skill_sha256"],
                ns=0,
            ),
            dict(event="baseline_reused", ns=0),
            dict(event="not-first-pass", ns=elapsed, evidence=digest(report)),
        ]
    )
    return dict(report=report, elapsed_ns=elapsed, cost=cost, host=host)


def run(args):
    start = time.monotonic_ns()
    old = args.replay is not None
    require(
        old == (args.out is None) and old == (args.expect is not None),
        "fresh output or replay with independent digest required",
    )
    root = delivery.gdn._folder(args.replay if old else args.out)
    if old:
        original = _load(root, "plan.json")
        saved = _load(root, "result.json")
        require(digest(saved) == args.expect, "different decode receipt")
        plan = _plan(args, original["commit"])
        require(digest(plan) == digest(original), "different decode plan")
        workers = {mode: _load(root, mode + ".json") for mode in worker.MODES}
        report = audit.summarize(plan, workers)
        require(
            digest(_result(plan, report, saved["elapsed_ns"], saved["host"])) == digest(saved),
            "different decode observations",
        )
        return saved
    require(not root.exists(), "use a fresh decode directory")
    plan = _plan(args, None)
    root.mkdir(parents=True, exist_ok=False)
    _write(root / "plan.json", plan)
    workers = {}
    with tempfile.TemporaryDirectory() as work:
        stage = Path(work) / "delivery"
        shutil.copytree(args.review / "delivery", stage)
        for mode in worker.MODES:
            data = _child(root, stage, plan, mode)
            # Do not time a path until every layer and logical state passed on the new inputs.
            workers[mode] = data
            require(len({x["pid"] for x in workers.values()}) == len(workers), "reused process")
            audit.collect(plan, data, mode, workers[worker.CHECK]["answers"], defaultdict(dict), {})
    require(not stage.exists(), "private package not removed")
    report = audit.summarize(plan, workers)
    host = dict(
        system=platform.system(),
        python=platform.python_version(),
        torch=delivery.gdn.TORCH,
        transformers=delivery.gdn.norm.VERSION,
        threads=1,
    )
    require(
        digest(_plan(args, plan["commit"])) == digest(plan),
        "decode inputs changed during collection",
    )
    result = _result(plan, report, time.monotonic_ns() - start, host)
    _write(root / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("probe", "review", "extension", "timing"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--timing-sha256", required=True)
    files = parser.add_mutually_exclusive_group(required=True)
    files.add_argument("--out", type=Path)
    files.add_argument("--replay", type=Path)
    parser.add_argument("--expect", help="Required original result_sha256 for replay")
    parser.add_argument("--choice", type=int, nargs=2, metavar=("BATCH", "LIMIT"))
    args = parser.parse_args()
    saved = run(args)
    report = saved["report"]
    data = dict(
        result_sha256=digest(saved),
        replayed=args.replay is not None,
        **{
            name: report[name]
            for name in (
                "scope",
                "synthetic",
                "outcomes",
                "pairs",
                "distinct_profiles",
                "business_requests_credited",
                "service_evidence",
                "deployment_permitted",
                "query_rewrite_measured",
            )
        },
    )
    if args.choice:
        data["choice"] = next(
            (r for r in report["choices"] if [r["batch"], r["limit"]] == args.choice),
            dict(action="unmeasured", cuts=None),
        )
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()

"""Audit the first greedy step under copied and immediately preceding prefix conditions."""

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

import switch_decode_feedback as follow
import switch_decode_review as previous
import switch_onset_audit as audit
import switch_onset_trial as worker
from switch_adaptation import _load
from switch_prefill_review import delivery, screen
from switch_qwen_cpu import _write
from switch_trial import digest, require, script_id

SCRIPTS = (
    "switch_onset_review",
    "switch_onset_trial",
    "switch_onset_policy",
    "switch_onset_cache",
    "switch_onset_audit",
    "switch_onset_metrics",
    "switch_decode_feedback",
    *previous.SCRIPTS,
)


def revision(commit=None):
    sha = screen._git("rev-parse", "HEAD") if commit is None else commit
    require(type(sha) is str and re.fullmatch("[0-9a-f]{40}", sha), "invalid first-step revision")
    paths = ["scripts/" + s + ".py" for s in SCRIPTS]
    require(
        set(screen._git("ls-tree", "-r", "--name-only", sha, "--", *paths).splitlines())
        == set(paths)
        and not screen._git("diff", "--name-only", sha, "--", *paths),
        "commit first-step sources before measuring",
    )
    return sha


def _plan(args, commit):
    stage = delivery.gdn._folder(args.decode)
    pinned = argparse.Namespace(
        **dict(vars(args), replay=stage, out=None, expect=args.decode_sha256)
    )
    verified = follow.run(pinned)
    require(digest(verified) == args.feedback_sha256, "different decode feedback")
    source = _load(stage, "plan.json")
    prior = _load(stage, "result.json")
    require(
        digest(prior) == args.decode_sha256 and digest(source) == prior["report"]["plan_sha256"],
        "different decode source",
    )
    return dict(
        schema="switch-onset-panel/v1",
        commit=revision(commit),
        scripts={s: script_id(s + ".py") for s in SCRIPTS},
        decode_sha256=args.decode_sha256,
        feedback_sha256=args.feedback_sha256,
        required_workload=verified["required_workload"],
        package=source["package"],
        weights_sha256=source["weights_sha256"],
        skill_sha256=source["skill_sha256"],
        inputs_sha256=source["inputs_sha256"],
        steps=8,
        prompt=16,
        cells=audit.select(source, verified),
        square=source["square"],
        warmup=1,
        blocks=8,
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
            str(screen.ROOT / "scripts/switch_onset_trial.py"),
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
        require(digest(saved) == args.expect, "different first-step receipt")
        plan = _plan(args, original["commit"])
        require(digest(plan) == digest(original), "different first-step plan")
        workers = {mode: _load(root, mode + ".json") for mode in worker.MODES}
        report = audit.summarize(plan, workers)
        require(
            digest(previous._result(plan, report, saved["elapsed_ns"], saved["host"]))
            == digest(saved),
            "different first-step observations",
        )
        return saved
    require(not root.exists(), "use a fresh first-step directory")
    plan = _plan(args, None)
    root.mkdir(parents=True, exist_ok=False)
    _write(root / "plan.json", plan)
    workers = {}
    profiles = defaultdict(dict)
    with tempfile.TemporaryDirectory() as work:
        stage = Path(work) / "delivery"
        shutil.copytree(args.review / "delivery", stage)
        for mode in worker.MODES:
            data = _child(root, stage, plan, mode)
            # Do not time a path until every layer and logical state passed on the new inputs.
            workers[mode] = data
            require(len({x["pid"] for x in workers.values()}) == len(workers), "reused process")
            audit.collect(
                plan,
                data,
                mode,
                workers[worker.decode.CHECK]["answers"],
                defaultdict(dict),
                profiles,
            )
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
        "first-step inputs changed during collection",
    )
    result = previous._result(plan, report, time.monotonic_ns() - start, host)
    _write(root / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("probe", "review", "extension", "timing", "decode"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--timing-sha256", required=True)
    parser.add_argument("--decode-sha256", required=True)
    parser.add_argument("--feedback-sha256", required=True)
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
        feedback_input_sha256=args.feedback_sha256,
        replayed=args.replay is not None,
        **{
            name: report[name]
            for name in (
                "scope",
                "synthetic",
                "outcomes",
                "pairs",
                "crossed_pairs",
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

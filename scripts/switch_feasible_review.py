"""Independently retest feasible CPU schedules under the pinned query_rewrite obligation."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform
import shutil
import tempfile
import time

import switch_feasible_audit as audit
import switch_onset_feedback as feedback
import switch_onset_review as parent
from switch_adaptation import _load
from switch_prefill_review import delivery, screen
from switch_qwen_cpu import _write
from switch_trial import digest, require, script_id

EXTRA = (
    "switch_feasible_review",
    "switch_feasible_audit",
    "switch_feasible_cost",
    "switch_feasible_policy",
    "switch_planner",
    "switch_onset_feedback",
)
CHECK = parent.worker.decode.CHECK
MODES = (CHECK, *parent.worker.DIRECT)


def revision(commit=None):
    sha = parent.revision(commit)
    paths = ["scripts/" + s + ".py" for s in EXTRA]
    require(
        set(screen._git("ls-tree", "-r", "--name-only", sha, "--", *paths).splitlines())
        == set(paths)
        and not screen._git("diff", "--name-only", sha, "--", *paths),
        "commit retest sources before measuring",
    )
    return sha


def prepare(args, commit):
    root = delivery.gdn._folder(args.onset)
    pinned = argparse.Namespace(
        **dict(vars(args), replay=root, out=None, expect=args.onset_sha256, anchor=False)
    )
    prior = feedback.run(pinned)
    require(prior["decode_feedback_sha256"] == args.feedback_sha256, "different decode feedback")
    source = _load(root, "plan.json")
    saved = _load(root, "result.json")
    history = saved["report"]
    raw = {m: _load(root, m + ".json") for m in parent.worker.MODES}
    require(
        digest(saved) == args.onset_sha256
        and digest(source) == history["plan_sha256"]
        and digest(raw) == history["observations_sha256"],
        "different first-step panel",
    )
    direct = {m: raw[m] for m in parent.worker.DIRECT}
    plan = dict(
        source,
        **audit.schedule(source, history, direct),
        schema="switch-feasible-panel/v1",
        commit=revision(commit),
        scripts={s: script_id(s + ".py") for s in (*EXTRA, *parent.SCRIPTS)},
        onset_sha256=digest(saved),
        onset_feedback_sha256=digest(prior),
        modes=list(MODES),
    )
    return plan, history, direct, raw[CHECK]["answers"]


def measure(root, review, plan, answers):
    _write(root / "plan.json", plan)
    workers = {}
    with tempfile.TemporaryDirectory() as work:
        stage = Path(work) / "delivery"
        shutil.copytree(review / "delivery", stage)
        for mode in MODES:
            data = parent._child(root, stage, plan, mode)
            # Verify all states, gold tokens and rollback before opening a timing worker.
            parent.audit.collect(plan, data, mode, answers, defaultdict(dict), {})
            workers[mode] = data
            require(len({x["pid"] for x in workers.values()}) == len(workers), "reused process")
    require(not stage.exists(), "private package not removed")
    return workers


def run(args):
    start = time.monotonic_ns()
    replay = args.replay is not None
    require(
        replay == (args.out is None) and replay == (args.expect is not None),
        "fresh output or replay with independent digest required",
    )
    root = delivery.gdn._folder(args.replay if replay else args.out)
    if replay:
        saved = _load(root, "result.json")
        require(digest(saved) == args.expect, "different retest receipt")
        original = _load(root, "plan.json")
        plan, *previous = prepare(args, original["commit"])
        require(digest(plan) == digest(original), "different retest plan")
        workers = {m: _load(root, m + ".json") for m in MODES}
        report = audit.summarize(plan, workers, *previous)
        require(
            digest(parent.previous._result(plan, report, saved["elapsed_ns"], saved["host"]))
            == args.expect,
            "different retest observations",
        )
        return saved
    require(not root.exists(), "use a fresh retest directory")
    plan, *previous = prepare(args, None)
    root.mkdir(parents=True, exist_ok=False)
    workers = measure(root, args.review, plan, previous[-1])
    report = audit.summarize(plan, workers, *previous)
    require(
        digest(prepare(args, plan["commit"])[0]) == digest(plan)
        and digest(_load(root, "plan.json")) == digest(plan)
        and digest({m: _load(root, m + ".json") for m in MODES}) == digest(workers),
        "retest inputs or observations changed during collection",
    )
    host = dict(
        system=platform.system(),
        python=platform.python_version(),
        torch=delivery.gdn.TORCH,
        transformers=delivery.gdn.norm.VERSION,
        threads=1,
    )
    elapsed = time.monotonic_ns() - start
    require(elapsed >= report["measured_windows"]["active_ns"], "invalid elapsed time")
    result = parent.previous._result(plan, report, elapsed, host)
    _write(root / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("probe", "review", "extension", "timing", "decode", "onset"):
        parser.add_argument("--" + key, required=True, type=Path)
    for key in ("timing", "decode", "feedback", "onset"):
        parser.add_argument("--" + key + "-sha256", required=True)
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
                "pairs",
                "reviewed",
                "measured_windows",
                "business_requests_credited",
                "device_requested",
                "service_evidence",
                "deployment_permitted",
                "query_rewrite_measured",
            )
        },
        fixed_batch_matrix=report["required_workload"]["fixed_batch_matrix"],
    )
    if args.choice:
        data["choice"] = next(
            (r for r in report["choices"] if [r["batch"], r["limit"]] == args.choice),
            dict(action="unmeasured", cuts=None),
        )
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()

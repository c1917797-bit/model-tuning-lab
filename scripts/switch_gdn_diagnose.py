"""Only after a replayed short-input latency rejection, diagnose dispatch with equal setup."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import switch_gdn_controls as controls
import switch_gdn_holdout as holdout
import switch_gdn_placebo as placebo
import switch_gdn_screen as screen
import switch_improve as feedback
import task_cost
from switch_adaptation import _load
from switch_qwen_cpu import _write
from switch_trial import digest, require, script_id

CODE = (
    "switch_gdn_controls",
    "switch_gdn_control_worker",
    "switch_gdn_placebo",
    "switch_gdn_diagnose",
)


def revision(sha=None):
    sha = sha or screen._git("rev-parse", "HEAD")
    paths = ["scripts/" + s + ".py" for s in CODE]
    require(isinstance(sha, str) and re.fullmatch("[0-9a-f]{40}", sha), "invalid source revision")
    tracked = screen._git("ls-tree", "-r", "--name-only", sha, "--", *paths).splitlines()
    require(
        set(paths) == set(tracked) and not screen._git("diff", "--name-only", sha, "--", *paths),
        "commit diagnostic scripts or use their original revision",
    )
    return sha


def qualify(report):
    """The short case is the rejected screen, 63 and 64 bracket the dispatch boundary."""
    rows = report["rows"]
    short = rows["5"]
    require(
        report["scope"] == "offline"
        and report["synthetic"] is True
        and report["service_evidence"]
        is report["device_requested"]
        is report["operator_enabled"]
        is report["deployment_permitted"]
        is False
        and report["control"] == "native"
        and report["next_action"] == "retain_native"
        and short["action"] == "hold_latency"
        and short["timing"][feedback.RATE]["median_paired_change"] > 0
        and all(short["timing"][feedback.DECODE][k] > 0 for k in ("native_first", "patched_first"))
        and rows["63"]["expected_dispatch"] == "hit"
        and rows["64"]["action"] == "fallback_only",
        "expected the independently measured short-prompt decode regression",
    )
    return dict(short=5, last_hit=63, first_fallback=64, reason="short_decode_regression")


def _context(probe, study, feedback_dir, prior, source):
    result = holdout.run(probe, study, feedback_dir, prior, replay=source)
    history = _load(source, "report.json")
    plan = _load(source, "plan.json")
    references = _load(source, "worker-0.json")
    require(
        result["replayed"] is True
        and result["report_sha256"] == digest(history)
        and history["plan_sha256"] == digest(plan)
        and history["workers_sha256"][0] == digest(references)
        and plan["built"]["kernel_sha256"] == placebo.CHUNK["kernel.py"]
        and plan["built"]["patch_sha256"] == placebo.CHUNK["patch.py"],
        "unbound holdout or different candidate source",
    )
    prompts = {
        k: ids for k, ids in plan["holdout"]["prompts"].items() if len(ids) in controls.LENGTHS
    }
    require(
        all(sum(len(x) == n for x in prompts.values()) == 2 for n in controls.LENGTHS)
        and max(map(len, prompts.values())) + max(controls.OUTPUTS)
        <= plan["holdout"]["max_position_embeddings"],
        "invalid control inputs",
    )
    review = dict(
        schema="switch-gdn-controls-plan/v1",
        qualifying_case=qualify(history),
        parent_report_sha256=digest(history),
        prompts=prompts,
        prefix_sha256={k: digest(references["references"][k]) for k in prompts},
        outputs=list(controls.OUTPUTS),
        arms=list(controls.ARMS),
        contrasts=controls.CONTRASTS,
        square=controls.SQUARE,
        processes=controls.PROCESSES,
        blocks=controls.BLOCKS,
        primary="tokens_per_second",
        warmups_per_request=1,
        minimum_wins=(2 * controls.PAIRS + 2) // 3,
        require_orders_processes_and_prompts=True,
        maximum_latency_increase=0,
        diagnostic_only=True,
    )
    spec = _load(probe, "integration-request.json")["state_probe"]
    return plan, review, spec, _load(probe, "case.json")


def _plan(plan, review, work, commit, old):
    scripts = {s: script_id(s + ".py") for s in CODE}
    binding = dict(evidence_sha256=digest([plan, review, scripts]), commit=commit)
    control = (placebo.verify if old else placebo.build)(work / "placebo", **binding)
    require(
        control["kind"] == "placebo"
        and control["kernel_sha256"] == placebo.CONTROL_SHA256
        and control["deployment_permitted"] is control["npu_candidate"] is False
        and control["archive_sha256"] != plan["built"]["archive_sha256"],
        "unbound or deployable dispatch control",
    )
    return dict(
        plan,
        controls=dict(review, commit=commit, scripts=scripts, binding=binding, placebo=control),
    )


def _worker(probe, stage, job, index, plan):
    env = dict(os.environ, **screen.OFFLINE)
    for k in ("PYTHONPATH", "PYTHONSTARTUP", "MST_GATE_PATCH_ENABLE", placebo.SWITCH):
        env.pop(k, None)
    if index != "restart":
        env[placebo.SWITCH] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).with_name("switch_gdn_control_worker.py")),
            str(probe),
            str(stage),
            str(job),
            str(index),
            digest(plan),
        ],
        cwd=screen.ROOT,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=420,
    )
    if result.returncode:
        raise RuntimeError(f"CPU control {index} failed\n{result.stderr[-1800:]}")
    data = json.loads(result.stdout)
    require(data["pid"] != os.getpid(), "expected independent process")
    return data


def _collect(probe, prior, work, plan):
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp).resolve()
        stage = job / "candidate"
        shutil.copytree(prior / "chunk" / "delivery", stage)
        shutil.copytree(work / "placebo", job / "placebo")
        _write(job / "plan.json", plan)
        for i in range(controls.PROCESSES):
            row = _worker(probe, stage, job, i, plan)
            _write(work / f"worker-{i}.json", row)
            rows.append(row)
    require(not job.exists(), "temporary package still installed")
    with tempfile.TemporaryDirectory() as tmp:
        clean = Path(tmp).resolve()
        _write(clean / "plan.json", plan)
        restart = _worker(probe, "-", clean, "restart", plan)
    _write(work / "restart.json", restart)
    return rows, restart


def run(probe, study, feedback_dir, prior, source, *, out=None, replay=None):
    require((out is None) != (replay is None), "choose output or replay")
    paths = [Path(p) for p in (probe, feedback_dir, prior, source, out or replay)]
    if study is not None:
        paths.append(Path(study))
    require(
        all(not os.fspath(p).startswith(("//", "\\\\")) and not p.is_symlink() for p in paths),
        "local directories required",
    )
    probe, feedback_dir, prior, source, work = [p.resolve() for p in paths[:5]]
    study = paths[-1].resolve() if study is not None else None
    require(
        all(
            work != p and work not in p.parents and p not in work.parents
            for p in [screen.ROOT, probe, feedback_dir, prior, source] + ([study] if study else [])
        ),
        "separate diagnostic output from repository and inputs",
    )
    old = replay is not None or work.exists()
    saved = _load(work, "plan.json") if old else None
    commit = revision(saved["controls"]["commit"] if old else None)
    previous, review, spec, case = _context(probe, study, feedback_dir, prior, source)
    if not old:
        work.mkdir(exist_ok=False)
        feedback._cost(
            work, "start", "--workload", source / "report.json", "--skill", Path(__file__).resolve()
        )
    try:
        plan = _plan(previous, review, work, commit, old)
        if old:
            require(digest(plan) == digest(saved), "control scripts, protocol or package drift")
            rows = [_load(work, f"worker-{i}.json") for i in range(controls.PROCESSES)]
            restart = _load(work, "restart.json")
        else:
            _write(work / "plan.json", plan)
            rows, restart = _collect(probe, prior, work, plan)
        report = controls.summarize(plan, rows, restart, spec, case)
        if old:
            require(digest(report) == digest(_load(work, "report.json")), "changed control report")
        else:
            _write(work / "report.json", report)
    except Exception as exc:
        if not old:
            _write(work / "failed.json", dict(error=type(exc).__name__, deployment_permitted=False))
            feedback._cost(work, "not-first-pass", "--evidence", work / "failed.json")
        raise
    if not old:
        feedback._cost(work, "first-pass", "--evidence", work / "report.json")
    journal = task_cost.read(work / "cost.jsonl")
    costs = task_cost.measure(journal)
    require(
        [r["event"] for r in journal] == ["start", "first-pass"]
        and costs["skill_sha256"] == task_cost.digest(Path(__file__))
        and costs["workload_sha256"] == task_cost.digest(source / "report.json")
        and costs["evidence_sha256"] == task_cost.digest(work / "report.json"),
        "cost journal drift",
    )
    return dict(
        schema=report["schema"],
        scope="offline",
        replayed=old,
        source_commit=commit,
        action=report["action"],
        decisions={k: v["decision"] for k, v in report["rows"].items()},
        report_sha256=digest(report),
        synthetic=True,
        operator_enabled=False,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", type=Path, required=True)
    cli.add_argument("--study", type=Path)
    cli.add_argument("--feedback", type=Path, required=True, dest="feedback_dir")
    cli.add_argument("--screen", type=Path, required=True, dest="prior")
    cli.add_argument("--holdout", type=Path, required=True, dest="source")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path)
    os.environ.update(screen.OFFLINE)
    print(json.dumps(run(**vars(cli.parse_args(argv))), sort_keys=True, allow_nan=False))

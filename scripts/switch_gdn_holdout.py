"""Independent, length-stratified review of an existing CPU chunk screen. No device actions."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import switch_gdn_screen as screen
import switch_gdn_validation as validation
import switch_improve as feedback
import task_cost
from switch_adaptation import _load
from switch_qwen_cpu import _write
from switch_trial import digest, require, script_id

CODE = (
    "switch_gdn_validation",
    "switch_gdn_holdout",
    "switch_gdn_holdout_worker",
    "switch_state_trace",
)


def revision(sha=None):
    sha = sha or screen._git("rev-parse", "HEAD")
    paths = ["scripts/" + s + ".py" for s in CODE]
    require(isinstance(sha, str) and re.fullmatch("[0-9a-f]{40}", sha), "invalid holdout revision")
    tracked = screen._git("ls-tree", "-r", "--name-only", sha, "--", *paths).splitlines()
    require(
        set(paths) == set(tracked) and not screen._git("diff", "--name-only", sha, "--", *paths),
        "commit holdout code or use its reviewed version",
    )
    return sha


def approved(result):
    row = result["results"].get("chunk", {})
    require(
        result["replayed"] is True
        and result["scope"] == "offline"
        and result["synthetic"] is True
        and result["service_evidence"]
        is result["operator_enabled"]
        is result["device_requested"]
        is result["deployment_permitted"]
        is False
        and result["control"] == "native"
        and row.get("action") == "independent_cpu_review",
        "chunk did not qualify for an independent CPU review",
    )
    return row


def _context(probe, study, feedback_dir, prior, commit):
    previous = _load(prior, "screen.json")
    result = screen.run(
        probe, study=study, feedback_dir=feedback_dir, replay=prior, kind=previous["selection"]
    )
    row = approved(result)
    chunk = prior / "chunk"
    plan = _load(chunk, "plan.json")
    upstream = _load(chunk, "report.json")
    case = _load(probe, "case.json")
    spec = _load(probe, "integration-request.json")["state_probe"]
    config = _load(probe / "target", "config.json")
    require(
        digest(previous) == digest({k: v for k, v in result.items() if k != "replayed"})
        and row["report_sha256"] == digest(upstream)
        and upstream["plan_sha256"] == digest(plan)
        and plan["built"]["archive_sha256"] == row["archive_sha256"]
        and plan["kind"] == "chunk"
        and plan["built"]["npu_candidate"] is False
        and plan["base"]["weights_sha256"] == spec["weights_sha256"]
        and spec["vocab_size"] == 128
        and config["max_position_embeddings"] == 128
        and case["baseline"]["max_model_len"] == 64,
        "screen report, delivery, input or length limit changed",
    )
    prompts = validation.inputs()
    require(
        max(map(len, prompts.values())) + 4 <= config["max_position_embeddings"]
        and len({digest(s) for s in prompts.values()}) == len(prompts)
        and all(ids != (validation.study.PROMPT * 25)[: len(ids)] for ids in prompts.values()),
        "repeated selection prompt or context overflow",
    )
    plan["holdout"] = dict(
        schema="switch-gdn-holdout/v1",
        commit=commit,
        scripts={s: script_id(s + ".py") for s in CODE},
        screen_sha256=digest(previous),
        qualifying_trial=row,
        prompts=prompts,
        processes=validation.PROCESSES,
        pairs_per_process_and_prompt=validation.PAIRS,
        prompt_variants=validation.PROMPTS,
        direct_cpu_only=True,
        max_position_embeddings=128,
        example_max_model_len=64,
        output_tokens=4,
        minimum_positive_pairs=16,
        require_both_orders=True,
        require_each_process_and_prompt=True,
        initial_gate="repeat_screen_per_length",
    )
    return plan, spec, case


def _worker(probe, stage, work, index, plan):
    env = dict(os.environ, **screen.OFFLINE)
    for k in ("MST_GATE_PATCH_ENABLE", "PYTHONPATH", "PYTHONSTARTUP"):
        env.pop(k, None)
    env[screen.delivery.SWITCH] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).with_name("switch_gdn_holdout_worker.py")),
            str(probe),
            str(stage),
            str(work),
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
        raise RuntimeError(f"CPU holdout worker {index} failed\n{result.stderr[-1800:]}")
    data = json.loads(result.stdout)
    require(data["pid"] != os.getpid(), "not an independent worker")
    return data


def run(probe, study, feedback_dir, prior, *, out=None, replay=None):
    require((out is None) != (replay is None), "choose output or replay")
    paths = [Path(p) for p in (probe, feedback_dir, prior, out or replay)]
    if study is not None:
        paths.append(Path(study))
    require(
        all(not os.fspath(p).startswith(("//", "\\\\")) and not p.is_symlink() for p in paths),
        "local directories only",
    )
    probe, feedback_dir, prior, work = [p.resolve() for p in paths[:4]]
    study = paths[4].resolve() if study is not None else None
    require(
        all(
            work != p and work not in p.parents and p not in work.parents
            for p in [screen.ROOT, probe, feedback_dir, prior] + ([study] if study else [])
        ),
        "separate holdout output from repository and inputs",
    )
    old = replay is not None or work.exists()
    saved = _load(work, "plan.json") if old else None
    commit = revision(saved["holdout"]["commit"] if old else None)
    plan, spec, case = _context(probe, study, feedback_dir, prior, commit)
    if old:
        require(digest(saved) == digest(plan), "holdout plan, artifacts or scripts changed")
    else:
        work.mkdir(exist_ok=False)
        _write(work / "plan.json", plan)
        feedback._cost(
            work, "start", "--workload", work / "plan.json", "--skill", Path(__file__).resolve()
        )
    try:
        workers = []
        for i in range(validation.PROCESSES):
            name = f"worker-{i}.json"
            if old:
                raw = _load(work, name)
            else:
                raw = _worker(probe, prior / "chunk" / "delivery", work, i, plan)
                _write(work / name, raw)
            workers.append(raw)
        report = validation.summarize(plan, workers, spec, case)
        if old:
            require(digest(report) == digest(_load(work, "report.json")), "changed holdout result")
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
        and costs["workload_sha256"] == task_cost.digest(work / "plan.json")
        and costs["evidence_sha256"] == task_cost.digest(work / "report.json"),
        "holdout cost journal drift",
    )
    return dict(
        schema=report["schema"],
        source_commit=commit,
        replayed=old,
        scope="offline",
        synthetic=True,
        control="native",
        operator_enabled=False,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
        report_sha256=digest(report),
        next_action=report["next_action"],
        replicated_lengths=report["replicated_lengths"],
        lengths={n: r["action"] for n, r in report["rows"].items()},
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", type=Path, required=True)
    cli.add_argument("--study", type=Path)
    cli.add_argument("--feedback", dest="feedback_dir", type=Path, required=True)
    cli.add_argument("--screen", dest="prior", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path)
    os.environ.update(screen.OFFLINE)
    print(json.dumps(run(**vars(cli.parse_args(argv))), sort_keys=True, allow_nan=False))

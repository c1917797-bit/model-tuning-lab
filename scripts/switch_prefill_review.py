"""Reproduce the tiny prefill failure before reviewing a local state adapter."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import switch_gdn_screen as screen
import switch_prefill_delivery as delivery
import switch_prefill_probe as probe
import task_cost
from switch_adaptation import _load
from switch_prefill_choice import choose
from switch_prefill_worker import ARMS, BATCHES
from switch_qwen_cpu import _write
from switch_trial import digest, require, script_id

MODES = ("native", "disabled", "enabled", "restart")
SCRIPTS = (
    "switch_loop",
    "switch_prefill_probe",
    "switch_prefill_choice",
    "switch_prefill_worker",
    "switch_prefill_review",
    "switch_prefill_runtime",
    "switch_prefill_delivery",
    "switch_gdn_screen",
    "switch_gdn_delivery",
    "switch_gated_norm",
    "switch_state_capture",
    "switch_patch",
    "switch_codegen",
    "switch_trial",
    "switch_hybrid_cpu",
    "switch_qwen_cpu",
    "switch_adaptation",
    "validate_monkeypatch_package",
    "task_cost",
)


def revision(commit=None):
    """Only build packages from the checked-in implementation. Documentation may advance."""
    sha = screen._git("rev-parse", "HEAD") if commit is None else commit
    require(type(sha) is str and re.fullmatch("[0-9a-f]{40}", sha), "bad prefill revision")
    paths = ["scripts/" + name + ".py" for name in SCRIPTS] + [
        "scripts/switch_prefill_templates/activate.py.in",
        "scripts/switch_gdn_templates/patch.py.in",
        "scripts/switch_gdn_templates/sitecustomize.py.in",
        "scripts/switch_patch_templates/1.0.0/run_with_patch.sh.in",
        ".agents/skills/runtime-monkeypatch-delivery/assets/template/MANIFEST.json",
        ".agents/skills/runtime-monkeypatch-delivery/scripts/validate_monkeypatch_package.py",
    ]
    listed = screen._git("ls-tree", "-r", "--name-only", sha, "--", *paths).splitlines()
    require(
        set(listed) == set(paths) and not screen._git("diff", "--name-only", sha, "--", *paths),
        "commit the reviewed prefill sources or use the original revision",
    )
    return sha


def qualify(prior):
    require(
        prior["schema"] == "switch-prefill-probe/v1"
        and prior["scope"] == "tiny_qwen3_next_cpu"
        and prior["synthetic"] is True
        and prior["device_requested"]
        is prior["performance_evidence"]
        is prior["deployment_permitted"]
        is False
        and prior["decision"] == "review_prefill_state"
        and prior["torch"] == delivery.gdn.TORCH
        and prior["transformers"] == delivery.gdn.norm.VERSION
        and prior["tolerance"] == probe.LIMIT
        and prior["seed"] == 719
        and len(prior["rows"]) == len(BATCHES) * len(probe.CUTS),
        "expected the pinned CPU prefill counterexample",
    )
    for batch in BATCHES:
        baseline = choose(prior["rows"], [], batch=batch, limit=8)
        bad = [r for r in prior["rows"] if r["batch"] == batch and r["cuts"] == [8, 8, 1]]
        require(
            baseline["cuts"] == list(probe.CUTS[2])
            and len(bad) == 1
            and bad[0]["first_bad_prefix"] == 16
            and bad[0]["top1_changes"] > 0,
            "expected failed cached block and a working serial alternative",
        )


def _worker(mode, stage=None, pins=None):
    env = dict(os.environ, **screen.OFFLINE)
    for k in (
        delivery.SWITCH,
        delivery.gdn.SWITCH,
        "MST_GATE_PATCH_ENABLE",
        "PYTHONPATH",
        "PYTHONSTARTUP",
    ):
        env.pop(k, None)
    if mode in ("enabled", "disabled"):
        env[delivery.SWITCH] = "1" if mode == "enabled" else "0"
    args = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(screen.ROOT / "scripts/switch_prefill_worker.py"),
    ]
    args += [
        mode,
        str(stage) if stage else "-",
        pins["evidence_sha256"] if pins else "-",
        pins["commit"] if pins else "-",
    ]
    result = subprocess.run(
        args, cwd=screen.ROOT, env=env, encoding="utf-8", capture_output=True, timeout=240
    )
    if result.returncode:
        raise RuntimeError(f"prefill worker {mode} failed\n{result.stderr[-1800:]}")
    data = json.loads(result.stdout)
    require(data["pid"] != os.getpid(), "expected isolated CPU worker")
    return data


def _activation(data, package, active):
    stats = data["activation"]
    require(
        stats["pid"] == data["pid"] and stats["active"] is active and stats["restored"] is True,
        "different prefill worker or missing rollback",
    )
    events = []
    hits = fallbacks = 0
    if active:
        # Two GDN layers per call. Four ablations each add a fresh and a cached block.
        widths = [w for cuts in probe.CUTS for w in cuts[1:] if w > 1]
        hits = 2 * len(BATCHES) * (len(widths) + len(ARMS))
        fallbacks = 2 * len(BATCHES) * (sum(map(len, probe.CUTS)) - len(widths) + len(ARMS))
        pins = {
            k: package[k]
            for k in ("manifest_sha256", "patch_sha256", "kernel_sha256", "source_sha256")
        }
        for tag, hit, fallback in (
            ("ACTIVE", 0, 0),
            ("FALLBACK", 0, 1),
            ("HIT", 1, 2),
            ("ROLLBACK", hits, fallbacks),
        ):
            events.append(
                dict(
                    **pins,
                    kind="prefill",
                    role="cpu-worker",
                    pid=data["pid"],
                    event="MST_PREFILL_" + tag,
                    hit=hit,
                    fallback=fallback,
                )
            )
    require(
        digest([stats["hit"], stats["fallback"], stats["events"]])
        == digest([hits, fallbacks, events]),
        "unexpected prefill dispatch, package or release evidence",
    )


def _diagnose(ablations):
    """Only credit a state when removing that state alone reproduces a failure."""
    require(set(ablations) == {str(b) for b in BATCHES}, "missing batch ablation")
    for group in ablations.values():
        require(set(group) == set(ARMS), "missing state ablation")
        for arm, row in group.items():
            cache = row["cache_max_abs"]
            require(
                len(row["layer_max_abs"]) == 3
                and set(cache)
                == {"0.conv", "0.recurrent", "1.key", "1.value", "2.conv", "2.recurrent"},
                "missing ablation states",
            )
            errors = [*cache.values(), *row["layer_max_abs"], row["max_logit_delta"]]
            require(
                all(type(x) in (float, int) and 0 <= x < float("inf") for x in errors)
                and (max(errors) <= probe.LIMIT and row["top1_changes"] == 0) == (arm == "both")
                and (arm == "both" or row["max_logit_delta"] > probe.LIMIT)
                and (arm != "neither" or row["native_logit_delta"] <= probe.LIMIT),
                "state ablation does not explain the native failure",
            )
    return ["convolution_history", "recurrent_state"]


def _validate(prior, package, workers):
    require(set(workers) == set(MODES), "missing prefill lifecycle")
    pids = [w["pid"] for w in workers.values()]
    require(
        len(set(pids)) == len(MODES) and all(type(p) is int and p > 0 for p in pids),
        "expected separate worker processes",
    )
    for mode in ("native", "restart"):
        w = workers[mode]
        require(
            w["probe_sha256"] == digest(prior) and w["package_loaded"] is False,
            "changed native probe or restart",
        )
    for mode in ("disabled", "enabled"):
        w = workers[mode]
        _activation(w, package, mode == "enabled")
        require(
            w["weights_sha256"] == prior["weights_sha256"]
            and w["restored_sha256"] == digest(prior["rows"]),
            "weight or post-uninstall drift",
        )
    off, on = workers["disabled"], workers["enabled"]
    require(
        not off["ablation"] and digest(off["rows"]) == digest(prior["rows"]),
        "disabled behavior changed",
    )
    require(
        [(r["batch"], r["cuts"]) for r in on["rows"]]
        == [(r["batch"], r["cuts"]) for r in prior["rows"]]
        and all(r["aligned"] is True for r in on["rows"]),
        "incomplete or divergent patched prefixes",
    )
    for original, result in zip(prior["rows"], on["rows"]):
        if original["aligned"]:
            require(digest(original) == digest(result), "unrelated path changed")
    return dict(
        required_history=_diagnose(on["ablation"]),
        choices=[
            dict(batch=b, limit=n, **choose(off["rows"], on["rows"], batch=b, limit=n))
            for b in BATCHES
            for n in (16, 8, 7)
        ],
    )


def _stable(workers):
    """Compare fresh execution with the original after checking all process identities."""
    normalized = json.loads(json.dumps(workers))
    for w in normalized.values():
        del w["pid"]
        if "activation" in w:
            del w["activation"]["pid"]
            for event in w["activation"]["events"]:
                del event["pid"]
    return digest(normalized)


def _cost(plan, report, started, finished):
    return task_cost.measure(
        [
            dict(
                event="start", ns=started, workload=plan["probe_sha256"], skill=plan["skill_sha256"]
            ),
            dict(event="baseline_reused", ns=started),
            dict(event="not-first-pass", ns=finished, evidence=digest(report)),
        ]
    )


def run(prior_file, *, out=None, replay=None):
    """Validate a prior CPU counterexample; never import code from an evidence bundle."""
    start = time.monotonic_ns()
    require((out is None) != (replay is None), "select out or replay")
    prior = _load(prior_file.parent.resolve(), prior_file.name)
    qualify(prior)
    old = replay is not None
    root = delivery.gdn._folder(replay if old else out)
    saved = _load(root, "review.json") if old else None
    commit = revision(saved["report"]["plan"]["commit"] if old else None)
    plan = dict(
        commit=commit,
        probe_sha256=digest(prior),
        scripts={s: script_id(s + ".py") for s in SCRIPTS},
        skill_sha256=task_cost.digest(delivery.patch.SKILL / "SKILL.md"),
        batches=list(BATCHES),
        limits=[16, 8, 7],
        interventions=list(ARMS),
        tolerance=probe.LIMIT,
        synthetic=True,
        scope="tiny_qwen3_next_cpu",
    )
    pins = dict(evidence_sha256=digest(plan), commit=commit)
    folder = root / "delivery"
    if old:
        require(
            {f.name for f in root.iterdir()} == {"delivery", "review.json"}
            and digest(saved["report"]["plan"]) == digest(plan),
            "review plan drift",
        )
        package = delivery.verify(folder, **pins)
        previous = saved["workers"]
        decision = _validate(prior, package, previous)
        require(
            digest(saved["report"]["decision"]) == digest(decision)
            and saved["report"]["workers_sha256"] == digest(previous)
            and saved["report"]["observations_sha256"] == _stable(previous)
            and digest(saved["cost"])
            == digest(_cost(plan, saved["report"], 0, saved["elapsed_ns"])),
            "changed review receipts",
        )
    else:
        require(not root.exists(), "use a fresh review directory")
    # Independent reproduction is mandatory before building or applying a patch.
    workers = {"native": _worker("native")}
    require(
        workers["native"]["probe_sha256"] == plan["probe_sha256"],
        "counterexample did not reproduce",
    )
    if not old:
        root.mkdir(parents=True, exist_ok=False)
        package = delivery.build(folder, **pins)
    with tempfile.TemporaryDirectory() as work:
        stage = Path(work) / "stage"
        shutil.copytree(folder, stage)
        for mode in ("disabled", "enabled"):
            fresh = _worker(mode, stage, pins)
            _activation(fresh, package, mode == "enabled")
            if mode == "disabled":
                require(
                    digest(fresh["rows"]) == digest(prior["rows"])
                    and fresh["restored_sha256"] == digest(prior["rows"]),
                    "disabled control did not reproduce",
                )
            workers[mode] = fresh
    require(not stage.exists(), "temporary installation remains")
    workers["restart"] = _worker("restart")
    decision = _validate(prior, package, workers)
    if old:
        require(_stable(workers) == _stable(previous), "changed fresh worker results")
    report = dict(
        schema="switch-prefill-review/v1",
        plan=plan,
        package=package,
        decision=decision,
        observations_sha256=_stable(workers),
        workers_sha256=digest(previous if old else workers),
        device_requested=False,
        deployment_permitted=False,
        performance_evidence=False,
        service_evidence=False,
        operator_generated=False,
        default_enabled=False,
        quality_accepted=False,
        native_restart_verified=True,
    )
    if old:
        require(digest(report) == digest(saved["report"]), "changed prefill report")
    else:
        elapsed = time.monotonic_ns() - start
        _write(
            root / "review.json",
            dict(
                report=report,
                workers=workers,
                elapsed_ns=elapsed,
                cost=_cost(plan, report, 0, elapsed),
            ),
        )
    return report


def main(args=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", type=Path, required=True)
    files = cli.add_mutually_exclusive_group(required=True)
    files.add_argument("--out", type=Path)
    files.add_argument("--replay", type=Path)
    opts = cli.parse_args(args)
    report = run(opts.probe, out=opts.out, replay=opts.replay)
    print(
        json.dumps(
            dict(
                replayed=opts.replay is not None,
                report_sha256=digest(report),
                observations_sha256=report["observations_sha256"],
                package=report["package"]["status"],
                decision=report["decision"],
                deployment_permitted=False,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()

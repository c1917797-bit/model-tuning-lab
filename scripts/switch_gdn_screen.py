"""Screen independent, opt-in CPU GDN patches from a replayed native investigation."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import switch_followup
import switch_gdn_compare as compare
import switch_gdn_delivery as delivery
import switch_gdn_profile as gdn
import switch_improve as feedback
import task_cost
from switch_adaptation import _load
from switch_qwen_cpu import _write
from switch_trial import digest, require, script_id

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = (
    "switch_gdn_screen",
    "switch_gdn_compare",
    "switch_gdn_worker",
    "switch_gdn_delivery",
    "switch_gdn_profile",
    "switch_qwen_cpu",
    "switch_hybrid_cpu",
    "switch_hybrid_study",
    "switch_followup",
    "switch_improve",
    "switch_trial",
    "switch_gdn_lengths",
    "switch_conv_history",
    "switch_state_capture",
    "switch_patch",
    "switch_codegen",
    "switch_gated_norm",
    "validate_monkeypatch_package",
    "task_cost",
)
OFFLINE = dict(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    TORCH_DEVICE_BACKEND_AUTOLOAD="0",
    HF_HUB_DISABLE_TELEMETRY="1",
    USE_TF="0",
    USE_FLAX="0",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def revision(commit=None):
    """Pin the measured source, allowing a later docs-only commit."""
    sha = commit or _git("rev-parse", "HEAD")
    require(isinstance(sha, str) and re.fullmatch("[0-9a-f]{40}", sha), "bad source revision")
    paths = ["scripts/" + s + ".py" for s in SCRIPTS]
    paths.extend(["scripts/switch_gdn_kernels/" + s + ".py" for s in compare.TARGETS])
    paths.extend(
        [
            "scripts/switch_gdn_templates/patch.py.in",
            "scripts/switch_gdn_templates/sitecustomize.py.in",
            "scripts/switch_patch_templates/1.0.0/run_with_patch.sh.in",
            ".agents/skills/runtime-monkeypatch-delivery/assets/template/MANIFEST.json",
            ".agents/skills/runtime-monkeypatch-delivery/scripts/validate_monkeypatch_package.py",
        ]
    )
    tracked = _git("ls-tree", "-r", "--name-only", sha, "--", *paths).splitlines()
    require(
        set(paths) == set(tracked) and not _git("diff", "--name-only", sha, "--", *paths),
        "commit the reviewed GDN sources first or replay their original revision",
    )
    return sha


def candidates(decision):
    """Only take actions justified by both measured profiles and bound follow-up results."""
    review = decision["feedback"]
    findings = decision["followup"]
    for row in (decision, review, findings):
        require(
            row["scope"] == "offline"
            and row["synthetic"] is True
            and row["device_requested"]
            is row["service_evidence"]
            is row["deployment_permitted"]
            is False,
            "CPU feedback only",
        )
    require(
        review["control"] == "native" and review["operator_enabled"] is False,
        "require an unchanged native control",
    )
    found = {}
    for kind, (phase, key, _) in compare.TARGETS.items():
        target = decision["targets"].get(phase, {})
        info = findings["completed"].get(phase)
        if not info or target.get("largest_tracked") != key or phase not in review["focus"]:
            continue
        if kind == "chunk":
            ratio = info["boundary"]["64_to_65"]
            if not (
                info["diagnostic"] == "lengths"
                and target["next_action"] == "compare_lengths_around_chunk_boundary"
                and target["within_gdn"]["inferred_padding_tokens"] > 0
                and min(ratio["median_forward_ratio"], ratio["median_reverse_ratio"]) > 1
            ):
                continue
        else:
            costs = info["totals"]
            if not (
                info["diagnostic"] == "convolution"
                and target["next_action"] == "inspect_convolution_history"
                and costs["computed_macs"] > costs["used_macs"] > 0
                and costs["discarded_macs"] == costs["computed_macs"] - costs["used_macs"]
            ):
                continue
        found[kind] = dict(phase=phase, call=key, diagnosis=target, check=info)
    return found


def _context(probe, study, feedback_dir):
    decision = switch_followup.run(probe, prior=study, replay=feedback_dir)
    require(
        decision.pop("replayed") is True and decision.pop("feedback_replayed") is True,
        "must use existing evidence",
    )
    base, _, gold = feedback.study._source(probe)
    require(digest(base) == decision["feedback"]["subject_sha256"], "different CPU subject")
    sites = gdn._sites((probe / gdn.FILENAME).read_bytes())
    offered = candidates(decision)
    refs = {}
    if "chunk" in offered:
        info = _load(feedback_dir / "followup" / "lengths", "report.json")
        require(digest(info) == offered["chunk"]["check"]["evidence_sha256"], "changed lengths")
        refs = {n: r["state_sha256"] for n, r in info["profile"].items()}
    return dict(
        base=base,
        sites=sites,
        feedback_sha256=digest(decision),
        offered=offered,
        answer=digest([r["token_sha256"] for r in gold]),
        refs=refs,
    )


def _plan(context, kind, path, commit, old):
    require(kind in context["offered"], "missing eligible phase or measured opportunity")
    binding = dict(evidence_sha256=digest([kind, context]), commit=commit)
    build = delivery.verify if old else delivery.build
    built = build(kind, path / "delivery", **binding)
    require(
        built["npu_candidate"] is built["deployment_permitted"] is False
        and built["backend"] == "cpu",
        "expected CPU-only package",
    )
    # Extra lengths exercise activation, output and native fallback. They are never service requests.
    lengths = [16, 32, 63, 64, 65, 127, 128] if kind == "chunk" else [63, 64, 65, 127]
    boundary = [
        dict(
            length=n,
            decode_steps=int(kind == "conv"),
            eligible=kind == "conv" or n < 64,
            prior_step=context["refs"].get(str(n)),
        )
        for n in lengths
    ]
    return dict(
        schema="switch-gdn-trial/v1",
        kind=kind,
        base=context["base"],
        sites=context["sites"],
        answer=context["answer"],
        feedback_sha256=context["feedback_sha256"],
        hypothesis=context["offered"][kind],
        boundary=boundary,
        binding=binding,
        built=built,
        scripts={k: script_id(k + ".py") for k in SCRIPTS},
        repetitions=dict(timing=compare.TIMING_PAIRS, profile=compare.PROFILE_PAIRS),
        primary=feedback.RATE,
        minimum_faster_fraction=[2, 3],
        require_both_orders=True,
        max_latency_increase=0,
        scope="offline",
        synthetic=True,
        device_requested=False,
        deployment_permitted=False,
    )


def _worker(probe, path, stage, mode, plan):
    env = dict(os.environ, **OFFLINE)
    for k in ("MST_GATE_PATCH_ENABLE", delivery.SWITCH, "PYTHONPATH", "PYTHONSTARTUP"):
        env.pop(k, None)
    if mode != "uninstalled":
        env[delivery.SWITCH] = "0" if mode == "disabled" else "1"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(ROOT / "scripts/switch_gdn_worker.py"),
            str(probe),
            str(path),
            str(stage) if stage is not None else "-",
            mode,
            digest(plan),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        encoding="utf8",
        timeout=240,
    )
    if result.returncode:
        raise RuntimeError(f"GDN worker {mode} failed\n{result.stderr[-1800:]}")
    data = json.loads(result.stdout)
    require(data["pid"] != os.getpid(), "need an independent process")
    return data


def _collect(probe, path, plan):
    controls = {}
    # The signed-off evidence lives outside the temporary runtime installation.
    with tempfile.TemporaryDirectory() as work:
        stage = Path(work) / "candidate"
        shutil.copytree(path / "delivery", stage)
        for mode in ("disabled", "enabled"):
            controls[mode] = _worker(probe, path, stage, mode, plan)
            _write(path / (mode + ".json"), controls[mode])
    require(not stage.exists(), "runtime copy still installed")
    controls["uninstalled"] = _worker(probe, path, None, "uninstalled", plan)
    _write(path / "uninstalled.json", controls["uninstalled"])
    _write(path / "controls.json", controls)
    compare.check_controls(controls, plan)
    # No timing before independent disable/enable/uninstall and all layer gates have passed.
    samples = _worker(probe, path, path / "delivery", "measure", plan)
    _write(path / "samples.json", samples)
    return controls, samples


def _trial(probe, context, kind, path, commit, old):
    require(not path.is_symlink(), "unexpected trial link")
    if not old:
        path.mkdir(exist_ok=False)
        feedback._cost(
            path, "start", "--workload", probe / "case.json", "--skill", Path(__file__).resolve()
        )
    try:
        plan = _plan(context, kind, path, commit, old)
        if old:
            require(digest(_load(path, "plan.json")) == digest(plan), "plan, input or script drift")
            controls = _load(path, "controls.json")
            for mode in compare.MODES:
                require(
                    digest(controls[mode]) == digest(_load(path, mode + ".json")),
                    "changed process record",
                )
            samples = _load(path, "samples.json")
        else:
            _write(path / "plan.json", plan)
            controls, samples = _collect(probe, path, plan)
        report = compare.summarize(controls, samples, plan)
        if old:
            require(digest(_load(path, "report.json")) == digest(report), "changed trial report")
        else:
            _write(path / "report.json", report)
    except Exception as exc:
        if not old:
            _write(path / "failed.json", dict(error=type(exc).__name__, deployment_permitted=False))
            feedback._cost(path, "not-first-pass", "--evidence", path / "failed.json")
        raise
    if not old:
        feedback._cost(path, "first-pass", "--evidence", path / "report.json")
    journal = task_cost.read(path / "cost.jsonl")
    costs = task_cost.measure(journal)
    require(
        [r["event"] for r in journal] == ["start", "first-pass"]
        and costs["skill_sha256"] == task_cost.digest(Path(__file__))
        and costs["workload_sha256"] == task_cost.digest(probe / "case.json")
        and costs["evidence_sha256"] == task_cost.digest(path / "report.json"),
        "invalid trial journal",
    )
    return dict(
        action=report["action"],
        report_sha256=digest(report),
        archive=plan["built"]["archive"],
        archive_sha256=report["archive_sha256"],
        primary_change=report["timing"][feedback.RATE]["median_paired_change"],
    )


def run(probe, *, feedback_dir, study=None, out=None, replay=None, kind="auto"):
    require((out is None) != (replay is None), "choose output or replay")
    paths = [Path(v) for v in (probe, feedback_dir, study, out, replay) if v is not None]
    require(
        all(not os.fspath(p).startswith(("//", "\\\\")) and not p.is_symlink() for p in paths),
        "use local directories without symlinks",
    )
    probe, feedback_dir = paths[0].resolve(), paths[1].resolve()
    study = Path(study).resolve() if study is not None else None
    work = paths[-1].resolve()
    require(
        all(
            work != p and p not in work.parents and work not in p.parents
            for p in (ROOT, probe, feedback_dir, *([study] if study else []))
        ),
        "keep results outside inputs and git",
    )
    old = replay is not None or work.exists()
    saved = _load(work, "screen.json") if old else None
    commit = revision(saved["commit"] if old else None)
    context = _context(probe, study, feedback_dir)
    kinds = sorted(context["offered"]) if kind == "auto" else [kind]
    require(set(kinds) <= set(context["offered"]), "requested candidate unsupported by feedback")
    if old:
        require(
            saved["selection"] == kind
            and sorted(saved["results"]) == kinds
            and saved["context_sha256"] == digest(context),
            "changed screen",
        )
    else:
        work.mkdir(exist_ok=False)
    results = {}
    failures = []
    for key in kinds:
        try:
            results[key] = _trial(probe, context, key, work / key, commit, old)
        except Exception as exc:
            if old:
                raise
            failures.append((key, exc))
    if failures:
        _write(work / "incomplete.json", dict(completed=results, failed=[k for k, _ in failures]))
        raise RuntimeError("some CPU trials failed; review incomplete.json") from failures[0][1]
    result = dict(
        schema="switch-gdn-screen/v1",
        commit=commit,
        selection=kind,
        context_sha256=digest(context),
        results=results,
        control="native",
        operator_enabled=False,
        service_evidence=False,
        synthetic=True,
        scope="offline",
        device_requested=False,
        deployment_permitted=False,
    )
    if old:
        require(digest(result) == digest(saved), "different final CPU screen")
    else:
        _write(work / "screen.json", result)
    return dict(result, replayed=old)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", required=True, type=Path)
    cli.add_argument("--feedback", dest="feedback_dir", required=True, type=Path)
    cli.add_argument("--study", type=Path)
    cli.add_argument("--kind", choices=("auto", *compare.TARGETS), default="auto")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path)
    os.environ.update(OFFLINE)
    print(json.dumps(run(**vars(cli.parse_args(argv))), sort_keys=True, allow_nan=False))

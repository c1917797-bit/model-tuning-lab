"""Maintainer control plane for local adaptation, trace analysis and learning."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import switch_codegen
import switch_graph
import switch_loop
import switch_memory
import switch_tuning as tuning
from switch_record import write_new
from switch_trial import digest, require, script_id

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "switch_graph"
load = switch_loop.load


def save(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)


def identities():
    return {
        f: script_id(f)
        for f in (
            "switch_graph.py",
            "switch_codegen.py",
            "switch_cpu.py",
            "switch_planner.py",
            "switch_tuning.py",
            "switch_memory.py",
            "switch_pair_risk.py",
            "switch_arrival_tail.py",
            "switch_arrival_steps.py",
            "switch_p0.py",
            "switch_rewrite.py",
            "switch_delta.py",
            "switch_draft.py",
            "switch_capture.py",
            "switch_cost.py",
            "switch_loop.py",
            "switch_probe.py",
            "switch_trial.py",
        )
    }


def prepare(model, catalog, config, out, effort=None):
    """Stop on unsupported semantics. Never import or execute the supplied model."""
    if effort is not None:
        import switch_cost

        prices = switch_cost.calibrate(catalog, effort)
        save(out / "effort.json", prices)
        catalog = prices["catalog"]
    graph = switch_graph.analyze(model, catalog, config_path=config)
    save(out / "graph.json", graph)
    packages = []
    for i, task in enumerate(graph["generation_tasks"]):
        package = out / f"operator-{i}"
        switch_codegen.generate(task, package)
        result = switch_codegen.verify(package)
        require(result["rollback"] and result["intentional_corruption_rejected"], "oracle failed")
        packages.append(dict(node=task["node"], path=package.name, **result))
    unresolved = [
        gap
        for gap in graph["gaps"]
        if not any(
            p["node"] == gap.get("node") and gap["reason"] == "requires_generation"
            for p in packages
        )
    ]
    return dict(
        graph_sha256=graph["graph_sha256"],
        plan=graph["plan"],
        packages=packages,
        unresolved=unresolved,
        framework_tasks=graph["framework_tasks"],
        device_requested=False,
        deployment_permitted=False,
    )


def setup(out):
    from switch_rewrite import verify_rewrite
    from switch_delta import generate_verify

    skills, warnings = switch_loop.route(
        {"mode": "projection", "task": "model switch loop CPU reference"}
    )
    prepared = prepare(DEMO / "modeling.py", DEMO / "catalog.json", None, out)
    require(not prepared["unresolved"] and len(prepared["packages"]) == 1, "unexpected graph")
    entry = prepared["packages"][0]
    package = out / entry["path"]
    rewrite = verify_rewrite(load(out / "graph.json"), package)
    require(rewrite["activated"] and rewrite["rollback"], "rewrite failed")
    delta = generate_verify(out / "delta")
    spec = load(ROOT / "configs/switch_p0_cpu.json")
    spec.update(
        graph_sha256=prepared["graph_sha256"],
        operator_sha256=entry["manifest_sha256"],
        scripts=identities(),
        skills=skills,
    )
    report = dict(
        scope="cpu-reference-v1",
        preparation=prepared,
        rewrite=rewrite,
        delta=delta,
        warnings=warnings,
        device_requested=False,
        deployment_permitted=False,
    )
    return spec, package, report


def cpu(out):
    from switch_cpu import run

    spec, package, report = setup(out)
    report["screening"] = run(spec, package, lambda name, data: save(out / name, data))
    return report


def replay(folder):
    import torch
    from switch_cpu import Cell, prepare as prepare_case

    case = load(folder / "case.json")
    require(
        case["protocol"] == "cpu-reference-v1" and case["scripts"] == identities(),
        "scope or code drift",
    )
    report = load(folder / "report.json")
    actual = report.pop("screening")
    # Regenerate from trusted inputs. No archived Python file is ever executed.
    with tempfile.TemporaryDirectory() as tmp:
        clean = Path(tmp)
        spec, _, verified = setup(clean)
        require(digest(report) == digest(verified), "generation or rewrite evidence drift")
        for path in clean.rglob("*"):
            if path.is_file():
                relative = path.relative_to(clean)
                require(
                    path.read_bytes() == (folder / relative).read_bytes(),
                    "artifact drift: " + str(relative),
                )
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        expected, _, _ = prepare_case(
            Cell(spec["target"]["batch"], spec["target"]["input_tokens"]), spec
        )
        require(digest(case) == digest(expected), "CPU protocol, reference or runtime drift")
    finally:
        torch.set_num_threads(previous)
    receipts = []
    decisions = []
    while True:
        decision = tuning.plan(case, receipts)
        i = len(receipts)
        require(digest(decision) == digest(load(folder / f"decision-{i}.json")), "changed decision")
        if decision["next_action"] != "screen":
            break
        rec = load(folder / f"pair-{i}.json")
        require(rec["candidate"] == decision["selected"], "unscheduled treatment")
        receipts.append(rec)
        decisions.append(decision["method"])
    calls = len(receipts) * 2 * (case["repeats"] + 1) * case["target"]["output_tokens"]
    require(
        len(list(folder.glob("pair-*.json"))) == len(receipts)
        and len(list(folder.glob("decision-*.json"))) == len(receipts) + 1
        and digest(actual["terminal"]) == digest(decision)
        and actual["selected"] == [r["candidate"] for r in receipts]
        and actual["methods"] == decisions
        and actual["measurements"] == len(receipts)
        and actual["generated_calls"] == dict(cpu=calls, npu=0, fallback=0)
        and actual["protocol"] == case["protocol"]
        and actual["deployment_permitted"] is False,
        "unexpected or missing evidence",
    )
    return dict(
        scope=case["protocol"],
        verified=len(receipts),
        choices=actual["selected"],
        methods=decisions,
        device_requested=False,
        deployment_permitted=False,
    )


def intake(case, receipt, raw_sha):
    """Create an experiment proposal from an externally acquired stream pair. No promotion."""
    require(
        tuning.external_stream(case) and tuning.bound_sha(raw_sha),
        "only external paired service records",
    )
    name = receipt["candidate"]
    from switch_capture import verify_capture

    result = verify_capture(case, name, receipt)
    matched = not result["hard_failures"]
    decision = "inconclusive" if result["screening_pass"] else "rejected"
    item = dict(
        schema="model-tuning-experiment/v1",
        status="completed",
        decision=decision,
        scope="one matched service workload under review",
        owner="model-tuning-lab",
        objective="paired fixed-cohort TTFT / TPOT / output rate / reference screen",
        environment=case["target"],
        protocol=dict(
            name=case["protocol"],
            case_sha256=digest(case),
            limits=case["limits"],
            repetitions=case["repeats"],
            correctness_guardrails=["reference", "natural termination", "matched token counts"],
        ),
        results=result,
        artifacts=["sha256:" + raw_sha],
        decision_reason="Await independent review of acquisition, activation and scope.",
        next_loop="Recheck the raw receipt before assigning a decision or reviewing a lesson.",
    )
    return switch_memory.attach(
        item, tuning.strategy(case, name), gain=result["gain"], matched=matched, evidence=raw_sha
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    for action in ("cpu", "prepare"):
        sub = subs.add_parser(action)
        sub.add_argument("--out", type=Path, required=True)
        if action == "prepare":
            sub.add_argument("model", type=Path)
            sub.add_argument("catalog", type=Path)
            sub.add_argument("--config", type=Path)
            sub.add_argument("--effort", type=Path)
    subs.add_parser("replay").add_argument("folder", type=Path)
    sub = subs.add_parser("grid")
    sub.add_argument("spec", type=Path)
    sub.add_argument("--out", type=Path, required=True)
    sub = subs.add_parser("rank")
    sub.add_argument("case")
    sub.add_argument("pairs", nargs="*", type=Path)
    sub.add_argument("--before")
    sub = subs.add_parser("intake")
    sub.add_argument("case")
    sub.add_argument("pair", type=Path)
    sub.add_argument("--sha256", required=True)
    sub.add_argument("--register", help="explicit new experiment ID, never overwrites")
    sub = subs.add_parser("wait-bound")
    sub.add_argument("arrivals_ms")
    sub.add_argument("--width", type=int, required=True)
    sub.add_argument("--timeout-ms", type=float, required=True)
    opts = cli.parse_args(argv)
    if opts.action in ("cpu", "prepare"):
        opts.out.mkdir(exist_ok=False)
        if opts.action == "cpu":
            obj = cpu(opts.out)
        else:
            obj = prepare(opts.model, opts.catalog, opts.config, opts.out, opts.effort)
        save(opts.out / "report.json", obj)
    elif opts.action == "replay":
        obj = replay(opts.folder)
    elif opts.action == "grid":
        obj = tuning.expand_grid(load(opts.spec))
        save(opts.out, obj)
    elif opts.action == "rank":
        obj = tuning.plan(load(opts.case), [load(p) for p in opts.pairs], before=opts.before)
    elif opts.action == "intake":
        raw = opts.pair.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == opts.sha256, "receipt digest mismatch")
        obj = intake(load(opts.case), json.loads(raw), opts.sha256)
        if opts.register:
            write_new(obj, opts.register, ROOT / ".agents" / "experiments")
    else:
        obj = tuning.queue_bound(load(opts.arrivals_ms), opts.width, opts.timeout_ms)
    print(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

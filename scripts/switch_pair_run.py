"""Plan a local model switch, replay engine evidence or run a small CPU experiment."""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform

import switch_checkpoint
import switch_pair_intake as inventory
import switch_pair_memory as memory
import switch_pair_model as engines
import switch_pair_quality as quality
import switch_rewrite_dataset as rewrite
from switch_trial import digest, require, script_id

SCRIPTS = (
    "pair_run pair_intake pair_model pair_quality pair_timing pair_memory quality_pairs "
    "pair_risk checkpoint weight_files auxiliary hybrid_layout arch transition upstream "
    "state_trace state_capture planner rewrite_preflight rewrite_dataset rewrite_tokenizer trial"
).split()


def _read(path):
    return json.loads(
        inventory._local(path).read_text(encoding="utf-8-sig"),
        object_pairs_hook=switch_checkpoint._unique,
    )


def _environment():
    packages = {}
    for name in ("torch", "transformers", "safetensors", "tokenizers", "numpy", "scipy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(
        python=platform.python_version(),
        packages=packages,
        threads=1,
        cpu_sha256=digest(
            [
                platform.system(),
                platform.release(),
                platform.machine(),
                platform.processor(),
                os.cpu_count(),
            ]
        ),
    )


def _cover(src, dst, pair, new):
    """Minimize the count of changed interfaces, without approving an implementation."""
    from switch_planner import cover
    import switch_upstream

    arch = pair["architectures"]["target"]
    upstream = Path(inspect.getsourcefile(type(new)))
    if arch["model_type"] == "qwen3_next":
        draft = switch_upstream.draft(src, dst, upstream, dict.fromkeys(switch_upstream.ROLES, 1))
        require(
            all(
                draft[k + "_sha256"] == pair["architectures"][k]["sha256"]
                for k in ("source", "target")
            ),
            "upstream configuration drift",
        )
        options = {k: (v["covers"], v["cost"]) for k, v in draft["options"].items()}
    else:
        options = {"upstream-" + node: ([node], 1) for node in arch["nodes"]}
        options.update({"keep-" + node: ([node], 0) for node in pair["unchanged_signatures"]})
    plan = cover(arch["nodes"], options, [])
    return dict(
        selected=plan["selected"],
        changed_interfaces=int(plan["cost"]),
        source_sha256=engines.SOURCE if arch["model_type"] == "qwen3_next" else engines.QWEN3,
        reviewed=False,
        operator_generated=False,
        configuration="logits_to_keep",
        runtime_modified=False,
    )


def _prepare(src, dst, pair, transition, *, samples=None):
    from switch_rewrite_preflight import inspect_pair

    manifests = pair.get("manifests", {})
    entry = dict(checkpoints=manifests) if manifests else {}
    preflight = inspect_pair(entry, src, dst, rewrite.corpus())
    context = dict(
        schema="switch-pair-context/v1",
        intake_sha256=digest(pair),
        environment=_environment(),
        scripts={k: script_id("switch_" + k + ".py") for k in SCRIPTS},
        samples_sha256=hashlib.sha256(samples.read_bytes()).hexdigest() if samples else None,
    )
    facts = dict(
        context=context,
        intake=pair,
        tokenizer=preflight,
        scope="cpu_diagnostic",
        deployment_permitted=False,
        device_requested=False,
        service_training=False,
        performance_evidence=False,
        quality_evidence=False,
        action=pair["action"],
    )
    if transition is not None:
        decision = transition
        context.update(
            case_sha256=decision["case_sha256"], catalog_sha256=decision.get("catalog_sha256")
        )
        facts["transition"] = {
            k: decision[k]
            for k in (
                "action",
                "changed",
                "removed",
                "selected",
                "integration_gaps",
                "cost_hours",
                "identity_scope",
                "diagnostic_only",
                "operator_change_authorized",
            )
            if k in decision
        }
        if decision["action"] not in ("profile_and_tune", "review_integration"):
            facts["action"] = decision["action"]
            return facts
        if any(
            c["route"] not in ("reuse", "interface", "configuration")
            for c in decision.get("selected", [])
        ):
            facts["action"] = "review_implementation"
            return facts
    if not manifests:
        return facts
    if pair["layout_gaps"] or pair["tokenizer_changed"]:
        facts["action"] = "review_checkpoint" if pair["layout_gaps"] else "review_tokenizer"
        return facts
    facts["action"] = "check_models"
    return facts


def _check(facts, src, dst, samples):
    import torch

    pair = facts["intake"]
    manifests = pair["manifests"]
    rows = quality.probes(manifests, dst, samples)
    if samples:
        require(
            hashlib.sha256(samples.read_bytes()).hexdigest() == facts["context"]["samples_sha256"],
            "changed probe suite",
        )
    facts["context"].update(probes_sha256=digest(rows))
    prompts = [r["input_ids"] for r in rows]
    require(torch.get_num_threads() == 1, "one CPU thread required")
    old, new = (engines.load(p, manifests[k]) for k, p in (("source", src), ("target", dst)))
    facts.update(
        cover=_cover(src, dst, pair, new),
        model_specs={
            k: dict(
                weights_sha256=m["weights_sha256"],
                model_type=m["architecture"],
                vocab_size=m["vocab_size"],
                max_position_embeddings=m["max_position_embeddings"],
            )
            for k, m in (("old", manifests["source"]), ("new", manifests["target"]))
        },
        weights=dict(
            old=manifests["source"]["weights_sha256"], new=manifests["target"]["weights_sha256"]
        ),
    )
    traces = {}
    for name, model in (("source", old), ("target", new)):
        layout = pair["architectures"][name]["layer_types"]
        traces[name] = [engines.check(model, prompt, layout) for prompt in prompts]
    facts["states"] = traces
    if not all(t["passed"] for group in traces.values() for t in group):
        facts["action"] = "state_mismatch"
    else:
        panel = quality.evaluate(old, new, rows)
        facts["quality"] = panel
        facts["action"] = "measure" if panel["passed"] else "quality_veto"

    def acquire():
        import switch_pair_timing as timing

        return timing.measure(old, new, prompts)

    return prompts, acquire


def run(
    source,
    target,
    out,
    *,
    case=None,
    catalog=None,
    samples=None,
    source_id=None,
    target_id=None,
    replay=None,
    large=False,
    integration=None,
    evidence=None,
    evidence_sha256=None,
):
    src, dst, folder = map(inventory._local, (source, target, out))
    require(
        all(
            p.resolve() != folder.resolve() and p.resolve() not in folder.resolve().parents
            for p in (src, dst)
            if p.is_dir()
        ),
        "keep receipts outside both model directories",
    )
    if samples is not None:
        samples = inventory._local(samples)
        require(samples.stat().st_size <= 65536, "oversized probe suite")
    import switch_large_pair as full

    require((case is None) == (catalog is None), "need case and implementations together")
    require(integration is None or case is not None, "integration requires a reviewed case")
    require((evidence is None) == (evidence_sha256 is None), "need file and independent SHA-256")
    work, options = (_read(case), _read(catalog)) if case is not None else (None, None)
    pair, transition = full.intake(src, dst, work, options, integration, source_id, target_id)
    if (
        large
        or evidence
        or integration
        or full.is_large(pair)
        or any(not engines.eligible(m) for m in pair.get("manifests", {}).values())
    ):
        require(samples is None, "four-token CPU probes cannot evaluate an engine")
        return full.run(
            src, dst, folder, pair, work, options, transition, evidence, evidence_sha256, replay
        )
    facts = _prepare(src, dst, pair, transition, samples=samples)
    prompts, acquire = [], None
    if facts["action"] == "check_models":
        import torch

        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            prompts, acquire = _check(facts, src, dst, samples)
            first = memory.ledger(folder, facts, prompts, acquire, replay=replay)
            if (
                replay is not None
                or first["record"]["decision"]["action"] != "need_independent_confirmation"
            ):
                return first
            # At most one confirmation. Reload both checkpoints, repeat independent
            # state and answer checks, and reconstruct the first decision before timing.
            del acquire
            prompts, acquire = _check(facts, src, dst, samples)
            return memory.ledger(folder, facts, prompts, acquire)
        finally:
            torch.set_num_threads(threads)
    return memory.ledger(folder, facts, prompts, acquire, replay=replay)


def summary(stored):
    record = stored["record"]
    if record.get("schema") == "switch-large-pair/v1":
        from switch_large_pair import summary as large_summary

        return large_summary(stored)
    facts, decision = record["facts"], record["decision"]
    entry = facts["intake"]
    preflight = entry["fixed_batch_benchmark"]
    timing = decision.get("timing", {})
    return dict(
        scope=facts["scope"],
        action=decision["action"],
        selected=decision["selected"],
        receipt_sha256=stored["sha256"],
        context_sha256=digest(facts["context"]),
        previous_runs=decision["previous_runs"],
        intake=entry["action"],
        transition=facts.get("transition", {}).get("action"),
        changed=entry["changed"],
        tokenizer=facts["tokenizer"]["status"],
        quality_mode=facts.get("quality", {}).get("mode"),
        quality_reasons=facts.get("quality", {}).get("reasons", []),
        timing_reasons=timing.get("reasons", []) + timing.get("selection_reasons", []),
        arms=timing.get("arms"),
        fixed_batch_matrix=preflight["fixed_batch_matrix"],
        performance_evidence=False,
        quality_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("--out", type=Path, required=True, help="private ledger directory")
    cli.add_argument("--replay", help="verify an earlier receipt SHA-256 without retiming")
    cli.add_argument("--samples", type=Path, help="optional labeled four-token probes (JSONL)")
    cli.add_argument("--case", type=Path)
    cli.add_argument("--implementations", dest="catalog", type=Path)
    cli.add_argument(
        "--large", action="store_true", help="use the offline planner even for small checkpoints"
    )
    cli.add_argument("--integration", type=Path, help="reviewed integration evidence for this case")
    cli.add_argument("--evidence", type=Path, help="private engine evidence or rehearsal inputs")
    cli.add_argument("--evidence-sha256", help="independent SHA-256 of exact evidence file bytes")
    for k in ("source", "target"):
        cli.add_argument("--" + k + "-id", nargs=2, metavar=("NAME", "REVISION"))
    args = cli.parse_args(argv)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        HF_HUB_DISABLE_TELEMETRY="1",
        USE_TF="0",
        USE_FLAX="0",
    )
    try:
        stored = run(**vars(args))
        print(json.dumps(summary(stored), allow_nan=False, indent=2))
    except (
        ValueError,
        TypeError,
        OSError,
        KeyError,
        IndexError,
        RuntimeError,
        ImportError,
        ArithmeticError,
    ) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()

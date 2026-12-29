"""Exercise the installed Qwen3 implementation with tiny seeded weights, entirely on CPU."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile

from switch_adaptation import _load, _validate
from switch_arch import inspect_config
from switch_checkpoint import inventory, pin
from switch_trial import digest, require, script_id
from switch_transition import assess


def _write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False)


def _paths(model, ids, cache):
    return model(input_ids=ids, past_key_values=cache, use_cache=True)


def _embedded(model, ids, cache):
    return model(
        inputs_embeds=model.get_input_embeddings()(ids), past_key_values=cache, use_cache=True
    )


def _checkpoint(folder, cfg, model):
    """Write a real two-shard fixture, then independently read its entire state."""
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers

    folder.mkdir()
    _write(folder / "config.json", cfg)
    vocab = {f"tok{i}": i for i in range(cfg["vocab_size"])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="tok0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    # Canonical key order also makes the tokenizer file reproducible.
    _write(folder / "tokenizer.json", json.loads(tok.to_str()))
    _write(folder / "tokenizer_config.json", {"unk_token": "tok0"})
    stored = model.state_dict()
    index = {}
    for i in range(2):
        name = f"model-0000{i + 1}-of-00002.safetensors"
        shard = {k: stored[k] for k in sorted(stored)[i::2]}
        save_file(shard, str(folder / name))
        index.update({k: name for k in shard})
    _write(folder / "model.safetensors.index.json", {"weight_map": index})
    return inventory(folder)


def build(root, *, hybrid=False, operator_probe=False):
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import __version__ as version
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3ForCausalLM
    from switch_state_capture import capture, probe_spec

    torch.set_num_threads(1)
    require(not operator_probe or hybrid, "the gated norm probe requires the hybrid model")
    torch.random.default_generator.manual_seed(719)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        attn_implementation="eager",
        use_cache=True,
    )
    with torch.device("cpu"):
        model = Qwen3ForCausalLM(config).eval()
    dst = config.to_dict()
    dst["transformers_version"] = version
    dst["dtype"] = "float32"
    old, new = root / "source", root / "target"
    prior = _checkpoint(
        old, dst if hybrid else dict(dst, transformers_version="cpu-fixture-prior"), model
    )
    if hybrid:
        import switch_hybrid_cpu as mixed

        config, model = mixed.target(root, config)
        dst = dict(config.to_dict(), transformers_version=version, dtype="float32")
    current = _checkpoint(new, dst, model)
    pair = dict(
        source=pin(prior, "tiny-random-qwen3-prior", "fixture-0"),
        target=pin(
            current,
            "tiny-random-qwen3-next-cpu" if hybrid else "tiny-random-qwen3-cpu",
            "fixture-1",
        ),
    )
    restored = {}
    for file in sorted(new.glob("*.safetensors")):
        restored.update(load_file(str(file), device="cpu"))
    with torch.device("cpu"):
        model = type(model)(config).eval()
    model.load_state_dict(restored, strict=True)
    tokens = (
        Tokenizer.from_file(str(new / "tokenizer.json")).encode("tok7 tok99 tok51 tok6 tok12").ids
    )
    require(tokens == [7, 99, 51, 6, 12], "changed prompt encoding")
    src, info = (inspect_config(path) for path in (old, new))
    catalog = dict(
        cost_unit="hours",
        evidence="Only the seeded CPU example",
        reviewed=True,
        source_sha256=src["sha256"],
        target_sha256=info["sha256"],
        checkpoints_sha256=digest(pair),
        interactions=[],
        options=dict(
            reuse=dict(covers=["attention", "cache", "ffn"], mode="reuse", cost=0),
            embed=dict(covers=["model", "graph"], mode="adapt", kind="interface", cost=1),
        ),
    )
    cfg = dict(
        tp=1,
        dp=1,
        pp=1,
        batch=1,
        concurrency=1,
        max_model_len=64,
        max_num_seqs=1,
        max_num_batched_tokens=32,
        kv_cache_gib=1,
        graph=0,
        mtp=0,
        prefill_chunk=8,
        gdn=0,
        prefix_cache=0,
    )
    case = dict(
        schema="switch-space/v1",
        checkpoints=pair,
        model=dict(
            name=pair["target"]["name"],
            architecture=info["model_type"],
            dtype="FP32",
            framework=f"transformers={version}|torch={torch.__version__}",
            config_sha256=info["sha256"],
            weight_index_sha256=current["weight_index_sha256"],
            structure=info["features"],
            layer_types=info["layer_types"],
            max_position_embeddings=128,
            parameter_count=sum(p.numel() for p in model.parameters()),
        ),
        hardware=dict(
            soc="CPU-fixture",
            devices=1,
            tp_group_size=1,
            hbm_gib=8,
            reserve_gib=1,
            runtime_gib=1,
            allow_pp=False,
        ),
        limits=dict(
            dp1_only=True,
            pp1_only=True,
            allow_graph=False,
            allow_mtp=False,
            allow_gdn=False,
            allow_prefix_cache=False,
        ),
        workloads=[dict(batch=1, input_tokens=len(tokens), output_tokens=4, weight=1)],
        baseline=cfg,
        space=dict({k: [v] for k, v in cfg.items()}, prefill_chunk=[8, 16]),
        max_trials=2,
        max_candidates=2,
        state_probe=probe_spec(model, tokens, vocab_size=128),
    )
    case["synthetic"] = True
    if hybrid:
        catalog = mixed.catalog(root, pair)
    catalog["synthetic"] = True
    _write(root / "case.json", case)
    _write(root / "implementations.json", catalog)
    result = assess(case, old, new, catalog)
    require(result["action"] == "review_integration", result["reason"])
    work = result["integration_request"]
    _write(root / "integration-request.json", work)
    if hybrid:
        mixed.verify_model(root, case, model, tokens, work, operator_probe=operator_probe)
        return audit(root)
    source = Path(inspect.getsourcefile(type(model.get_input_embeddings()))).read_bytes()
    with (root / "embedding.py").open("xb") as f:
        f.write(source)
    entry = dict(
        file="embedding.py",
        source_sha256=hashlib.sha256(source).hexdigest(),
        symbol="Embedding.forward",
        positional=2,
        keywords=[],
    )
    bindings = dict(
        active=["embed", "reuse"],
        checks=dict(
            embed=dict(
                delivery="upstream",
                covers=["model", "graph"],
                interfaces=dict(model=entry, graph=entry),
            )
        ),
    )
    _write(root / "bindings.json", bindings)
    runtime = digest(
        [
            case["model"]["framework"],
            entry,
            script_id("switch_qwen_cpu.py"),
            torch.get_num_threads(),
        ]
    )
    capture(
        root,
        case,
        work,
        model,
        tokens,
        native=_paths,
        adapted=_embedded,
        runtime_sha256=runtime,
        author="offline-example",
    )
    return audit(root)


def audit(root):
    case = _load(root, "case.json")
    catalog = _load(root, "implementations.json")
    transition = assess(case, root / "source", root / "target", catalog)
    require(transition["action"] == "review_integration", transition["reason"])
    work = transition["integration_request"]
    target = transition["checkpoints"]["target"]
    require(digest(work) == digest(_load(root, "integration-request.json")), "changed work order")
    result = _validate(root, work, case, _load(root, "result.json"))
    hybrid_report = {}
    if case["model"]["architecture"] == "qwen3_next":
        from switch_hybrid_cpu import audit_hybrid

        hybrid_report["hybrid"] = audit_hybrid(root, case, work)
    require(result["scope"] == "offline", "example cannot certify a service")
    # Random per-invocation IDs deliberately differ in a new run.
    spec = work["state_probe"]
    return dict(
        schema="switch-qwen-cpu/v1",
        scope="offline",
        action="independent_review_required",
        model=case["model"]["name"],
        checkpoint=case["checkpoints"]["target"],
        text_tensors_checked=target["text_tensors_checked"],
        shards=target["shards"],
        parameters=target["parameter_count"],
        inputs=digest(work),
        states_sha256=result["states_sha256"],
        result_sha256=result["result_sha256"],
        runtime_sha256=result["runtime_sha256"],
        binding_sha256=result["binding_sha256"],
        producer_sha256=_load(root, "native.trace.json")["producer_sha256"],
        layers=work["layers"],
        decode_steps=spec["decode_steps"],
        repeats=spec["repeats"],
        layer_observations=2 * spec["repeats"] * (1 + spec["decode_steps"]) * work["layers"],
        **hybrid_report,
        device_requested=False,
        deployment_permitted=False,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path)
    cli.add_argument("--hybrid", action="store_true", help="switch tiny Qwen3 to Qwen3Next")
    cli.add_argument(
        "--operator-probe",
        action="store_true",
        help="also test an explicit CPU-only GDN operator gap",
    )
    args = cli.parse_args()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        HF_HUB_DISABLE_TELEMETRY="1",
        USE_TF="0",
        USE_FLAX="0",
    )
    if args.replay:
        root = args.replay.resolve()
        report = audit(root)
        require(
            args.hybrid == ("hybrid" in report)
            and args.operator_probe == bool(report.get("hybrid", {}).get("operator")),
            "replay requires the original hybrid and operator probe flags",
        )
        require(report == _load(root, "cpu-report.json"), "saved state report drift")
        with tempfile.TemporaryDirectory() as tmp:
            fresh = build(
                Path(tmp).resolve(), hybrid=args.hybrid, operator_probe=args.operator_probe
            )
            # Only the run-specific receipt may change. The archived receipt
            # was independently checked against all saved steps above.
            require(
                fresh["result_sha256"] != report["result_sha256"]
                and dict(fresh, result_sha256=report["result_sha256"]) == report,
                "fresh CPU inference differs",
            )
    else:
        args.out.mkdir(exist_ok=False)
        root = args.out.resolve()
        report = build(root, hybrid=args.hybrid, operator_probe=args.operator_probe)
        _write(root / "cpu-report.json", report)
    print(json.dumps(dict(report, replayed=bool(args.replay)), indent=2))


if __name__ == "__main__":
    main()

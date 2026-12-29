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


def build(root):
    import torch
    from transformers import __version__ as version
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3ForCausalLM
    from switch_state_capture import capture, probe_spec

    torch.set_num_threads(1)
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
    tokens = [7, 99, 51, 6, 12]
    dst = config.to_dict()
    dst["transformers_version"] = version
    _write(root / "source.json", dict(dst, transformers_version="cpu-fixture-prior"))
    _write(root / "target.json", dst)
    src, info = (inspect_config(root / name) for name in ("source.json", "target.json"))
    catalog = dict(
        cost_unit="hours",
        evidence="Only the seeded CPU example",
        reviewed=True,
        source_sha256=src["sha256"],
        target_sha256=info["sha256"],
        interactions=[],
        options=dict(
            reuse=dict(covers=["attention", "cache", "ffn"], mode="reuse", cost=0),
            embed=dict(covers=["model", "graph"], mode="adapt", kind="interface", cost=1),
        ),
    )
    index = {
        k: dict(shape=list(t.shape), dtype=str(t.dtype)) for k, t in model.state_dict().items()
    }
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
        model=dict(
            name="tiny-random-qwen3-cpu",
            architecture="qwen3",
            dtype="FP32",
            framework=f"transformers={version}|torch={torch.__version__}",
            config_sha256=info["sha256"],
            weight_index_sha256=digest(index),
            structure=info["features"],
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
    _write(root / "case.json", case)
    _write(root / "implementations.json", catalog)
    result = assess(case, root / "source.json", root / "target.json", catalog)
    require(result["action"] == "review_integration", result["reason"])
    work = result["integration_request"]
    _write(root / "integration-request.json", work)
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
    work = assess(case, root / "source.json", root / "target.json", catalog)["integration_request"]
    require(digest(work) == digest(_load(root, "integration-request.json")), "changed work order")
    result = _validate(root, work, case, _load(root, "result.json"))
    require(result["scope"] == "offline", "example cannot certify a service")
    # Random per-invocation IDs deliberately differ in a new run.
    spec = work["state_probe"]
    return dict(
        schema="switch-qwen-cpu/v1",
        scope="offline",
        action="independent_review_required",
        model=case["model"]["name"],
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
        device_requested=False,
        deployment_permitted=False,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path)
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
        require(report == _load(root, "cpu-report.json"), "saved state report drift")
        with tempfile.TemporaryDirectory() as tmp:
            fresh = build(Path(tmp).resolve())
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
        report = build(root)
        _write(root / "cpu-report.json", report)
    print(json.dumps(dict(report, replayed=bool(args.replay)), indent=2))


if __name__ == "__main__":
    main()

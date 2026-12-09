"""Load a first-layer block from a local Qwen3.6 BF16 checkpoint for single-card diagnosis."""

from collections import defaultdict
from hashlib import sha256
import json

from safetensors import safe_open
import torch
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM


def load_prefix(checkpoint, layers, device, dtype):
    if device.startswith("npu:"):
        import torch_npu  # noqa: F401
    config_bytes = (checkpoint / "config.json").read_bytes()
    index_bytes = (checkpoint / "model.safetensors.index.json").read_bytes()
    base = json.loads(config_bytes)["text_config"]
    layer_types = base["layer_types"][:layers]
    if not 4 <= layers <= 8 or set(layer_types) != {"linear_attention", "full_attention"}:
        raise ValueError("the slice must contain 4–8 initial Qwen layers with both attention types")
    config = Qwen3_5TextConfig.from_dict({**base, "layer_types": layer_types, "num_hidden_layers": layers})
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)
    target_dtype = getattr(torch, dtype)
    weight_map = json.loads(index_bytes)["weight_map"]
    selections = defaultdict(list)
    for name in model.state_dict():
        original = "model.language_model." + name[len("model."):] if name.startswith("model.") else name
        selections[weight_map[original]].append((name, original))
    state = {}
    destination = model.state_dict()
    for shard, tensors in selections.items():
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as source:
            for name, original in tensors:
                tensor = source.get_tensor(original)
                expected = destination[name]
                if tensor.shape != expected.shape or tensor.dtype != torch.bfloat16 and tensor.dtype != torch.float32:
                    raise ValueError(f"checkpoint tensor layout differs for {original}")
                state[name] = tensor.to(device=device, dtype=target_dtype)
    model.load_state_dict(state, strict=True, assign=True)
    # Nonpersistent frequencies are computed, and are absent from the shard index.
    rotary = type(model.model.rotary_emb)
    model.model.rotary_emb = rotary(config, device=device)
    if any(t.device.type == "meta" for t in model.buffers()):
        raise RuntimeError("unmaterialized checkpoint buffers")
    return model.eval(), {
        "random_weights": False, "truncated_checkpoint": True, "layers": layers,
        "original_layers": base["num_hidden_layers"], "dtype": dtype,
        "config_sha256": sha256(config_bytes).hexdigest(),
        "index_sha256": sha256(index_bytes).hexdigest(),
        "declared_local_shard_hashes_sha256": sha256((checkpoint.parent / "model-shards.sha256").read_bytes()).hexdigest()
        if (checkpoint.parent / "model-shards.sha256").is_file() else None,
    }


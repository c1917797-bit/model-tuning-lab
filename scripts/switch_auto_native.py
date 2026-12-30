"""Direct CPU execution for the dense Qwen3.5 text stack. No trust_remote_code."""

import gc
import hashlib
from pathlib import Path
import time

import switch_checkpoint as checkpoint
import switch_weight_files as files
from switch_trial import require


QUERY_BLOCK = 64
HEAD_BLOCK = 32


def _reserve(cfg, batch, width, span, *, low_peak=False):
    """Conservative FP32 headroom after loading weights, not a measured peak."""
    from switch_auto_cpu import _available

    require(
        all(type(n) is int for n in (batch, width, span))
        and 1 <= batch <= 16
        and 1 <= width <= span <= cfg.max_position_embeddings,
        "invalid padded CPU batch or context",
    )
    full = cfg.layer_types.count("full_attention")
    linear = cfg.layer_types.count("linear_attention")
    heads = cfg.linear_num_value_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    channels = 2 * cfg.linear_num_key_heads * dk + heads * dv
    # Include the longest cache and a temporary copy during dynamic KV growth.
    kv = 2 * (full + 1) * span * cfg.num_key_value_heads * cfg.head_dim
    states = (linear + 1) * (heads * dk * dv + channels * cfg.linear_conv_kernel_dim)
    # Both arms must fit the unoptimized projection. Include the last-logit clone,
    # eager scores/mask/softmax, FFN activations and padded GDN chunk temporaries.
    logits = (width + 1) * cfg.vocab_size
    eager = 4 * cfg.num_attention_heads * width * span
    dense = width * (8 * cfg.hidden_size + 4 * cfg.intermediate_size)
    padded = ((width + 63) // 64) * 64
    gdn = padded * heads * (8 * (dk + dv) + 4 * 64)
    if low_peak:
        # We keep KV/state for all layers, but only one layer's temporary arrays.
        # HF can still build a full shared causal/padding mask. Budget its creation
        # plus layer residuals, repeated GQA keys/values and an SDPA math fallback.
        shared = 4 * width * span + 4 * width * cfg.hidden_size
        qkv = (8 * width + 2 * span) * cfg.num_attention_heads * cfg.head_dim
        scores = 4 * cfg.num_attention_heads * min(width, QUERY_BLOCK) * span
        recurrence = gdn + 4 * heads * dk * dv
        backbone = shared + max(qkv + scores, recurrence, dense)
        # After the backbone returns, only hidden states, cache and one logits
        # block are live. Include the last-token copy on both arms.
        output = width * cfg.hidden_size + (min(width, HEAD_BLOCK) + 1) * cfg.vocab_size
        scratch = max(backbone, output)
    else:
        scratch = logits + eager + dense + gdn
    needed = 4 * batch * (kv + states + scratch) + (1 << 30)
    require(_available() >= needed, "insufficient CPU memory for padded FP32 forward")
    return needed


def _text(root, manifest, *, low_peak=False):
    import torch
    from safetensors import safe_open
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    require(
        manifest["architecture"] == "qwen3_5" and manifest["dtype"] == "BF16",
        "expected dense BF16 text checkpoint",
    )
    metadata, hashes = checkpoint._read(root)
    require(manifest["config_sha256"] == hashes["config.json"], "changed model configuration")
    text = metadata["config.json"]["text_config"]
    require(
        text["model_type"] == "qwen3_5_text"
        and not text.get("auto_map")
        and not text.get("quantization_config")
        and text.get("tie_word_embeddings") is False,
        "unsupported CPU model configuration",
    )
    cfg = Qwen3_5TextConfig.from_dict(text)
    cfg._attn_implementation = "sdpa" if low_peak else "eager"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg)
    # Strict parameter loading alone leaves nonpersistent RoPE buffers on meta.
    model.model.rotary_emb = type(model.model.rotary_emb)(config=cfg, device=torch.device("cpu"))
    expected = model.state_dict()
    state = {}
    prefix = "model.language_model."
    entries = files._inventory(root)
    for name in sorted(entries.keys() - {files.INDEX}):
        with safe_open(str(root / name), framework="pt", device="cpu") as src:
            for key in src.keys():
                if key == "lm_head.weight":
                    dest = key
                elif key.startswith(prefix):
                    dest = "model." + key[len(prefix) :]
                else:
                    require(key.startswith(("model.visual.", "mtp.")), "unexpected non-text branch")
                    continue
                require(dest in expected and dest not in state, "unexpected text weight")
                value = src.get_tensor(key)
                require(
                    value.dtype in (torch.float32, torch.bfloat16)
                    and value.shape == expected[dest].shape,
                    "different shape or dtype",
                )
                state[dest] = value.float()
    require(
        len(state) == manifest["text_tensors_checked"] and files._inventory(root) == entries,
        "text layout or weight files changed",
    )
    model.load_state_dict(state, strict=True, assign=True)
    require(
        all(t.device.type == "cpu" for t in (*model.parameters(), *model.buffers())),
        "non-CPU tensor or residual meta buffer",
    )
    return model.eval().requires_grad_(False)


def _tiles(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    """Bound even CPU SDPA's math fallback. The full key sequence is always visible."""
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    require(
        all(
            t.ndim == 4 and t.device.type == "cpu" and t.dtype == torch.float32
            for t in (query, key, value)
        )
        and key.shape == value.shape
        and key.shape[0] == query.shape[0]
        and key.shape[-1] == query.shape[-1]
        and dropout_p == 0,
        "unsupported CPU SDPA inputs",
    )
    batch, heads, length, _ = query.shape
    span = key.shape[2]
    require(
        (not is_causal or (attn_mask is None and span == length))
        and (
            attn_mask is None
            or (
                attn_mask.ndim in (2, 4)
                and attn_mask.shape[-1] == span
                and attn_mask.shape[-2] in (1, length)
                and (
                    attn_mask.ndim == 2
                    or (attn_mask.shape[0] in (1, batch) and attn_mask.shape[1] == 1)
                )
            )
        ),
        "unsupported CPU SDPA mask",
    )
    if key.shape[1] != heads:
        require(enable_gqa and heads % key.shape[1] == 0, "unsupported CPU GQA")
        groups = heads // key.shape[1]
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    output = torch.empty_like(query)
    for start in range(0, length, QUERY_BLOCK):
        end = min(start + QUERY_BLOCK, length)
        mask = attn_mask
        if is_causal:
            # A local is_causal=True would incorrectly reset query positions
            # to zero at every tile. Use the original absolute row indices.
            mask = (
                torch.arange(span, device="cpu") <= torch.arange(start, end, device="cpu")[:, None]
            )
        elif mask is not None and mask.shape[-2] != 1:
            mask = mask[..., start:end, :]
        output[:, :, start:end] = scaled_dot_product_attention(
            query[:, :, start:end], key, value, attn_mask=mask, scale=scale
        )
    return output


def _bounded(model, options, optimized, span):
    """One official backbone pass. Scope dispatch to this thread and this call."""
    import torch

    batch, width = options["input_ids"].shape
    cfg = model.config
    require(
        cfg._attn_implementation == "sdpa" and not torch.is_autocast_enabled("cpu"),
        "expected low-peak FP32 SDPA execution",
    )

    class Dispatch(torch.overrides.TorchFunctionMode):
        calls = 0

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.nn.functional.scaled_dot_product_attention:
                q = args[0] if args else kwargs["query"]
                k = args[1] if len(args) > 1 else kwargs["key"]
                require(
                    q.shape == (batch, cfg.num_attention_heads, width, cfg.head_dim)
                    and k.shape[-2] == span,
                    "different SDPA batch or cache span",
                )
                self.calls += 1
                return _tiles(*args, **kwargs)
            return func(*args, **kwargs)

    dispatch = Dispatch()
    with dispatch:
        out = model.model(**options)
    require(
        dispatch.calls == cfg.layer_types.count("full_attention") > 0,
        "inactive bounded CPU attention",
    )
    hidden = out.last_hidden_state
    require(
        hidden.shape == (batch, width, cfg.hidden_size) and hidden.dtype == torch.float32,
        "different CPU hidden states",
    )
    start = width - 1 if optimized else 0
    for offset in range(start, width, HEAD_BLOCK):
        end = min(offset + HEAD_BLOCK, width)
        scores = model.lm_head(hidden[:, offset:end])
        require(
            scores.shape == (batch, end - offset, cfg.vocab_size)
            and scores.dtype == torch.float32
            and scores.device.type == "cpu",
            "different CPU output projection",
        )
        if end == width:
            last = scores[:, -1, :].clone()
        del scores
    return last, out


class Native:
    """One model at a time. Generation and profile collection always use the CPU."""

    low_peak = False

    def __init__(self, path, manifest, *, low_peak=False):
        import torch

        require(torch.__version__.endswith("+cpu"), "CPU-only torch required")
        import transformers

        root = Path(path)
        require(type(low_peak) is bool, "boolean low-peak CPU switch required")
        self.low_peak = low_peak
        self.model = _text(root, manifest, low_peak=low_peak)
        self.metadata = dict(
            backend="transformers_qwen3_5_cpu",
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            compute="fp32",
            low_peak=low_peak,
            attention="cpu_sdpa_tiles" if low_peak else "eager",
            query_block=QUERY_BLOCK if low_peak else None,
            projection_block=HEAD_BLOCK if low_peak else None,
            implementation_sha256=hashlib.sha256(
                Path(
                    __import__(type(self.model).__module__, fromlist=["__file__"]).__file__
                ).read_bytes()
            ).hexdigest(),
            text_parameters=sum(p.numel() for p in self.model.parameters()),
            text_tensors=len(self.model.state_dict()),
            weights_sha256=manifest["weights_sha256"],
            rope_shape=list(self.model.model.rotary_emb.inv_freq.shape),
        )
        self.limit = self.model.config.max_position_embeddings
        self.last_profile_ns = {}

    def preflight(self, batch, width, limit):
        """Check both arms before the first forward, including all requested decode steps."""
        require(
            type(width) is int and type(limit) is int and limit > 0, "invalid CPU generation cap"
        )
        return _reserve(self.model.config, batch, width, width + limit, low_peak=self.low_peak)

    def close(self):
        self.model = None
        gc.collect()

    def _hooks(self):
        starts = {}
        names = ["linear_attn", "self_attn", "mlp", "lm_head"]
        self.last_profile_ns = dict.fromkeys(names, 0)

        def before(m, args):
            starts[m] = time.perf_counter_ns()

        def after(key, m):
            self.last_profile_ns[key] += time.perf_counter_ns() - starts.pop(m)

        handles = []
        for name, mod in self.model.named_modules():
            key = name.rsplit(".", 1)[-1]
            if key in names:
                handles.append(mod.register_forward_pre_hook(before))
                handles.append(mod.register_forward_hook(lambda m, a, o, k=key: after(k, m)))
        return handles

    def forward(
        self, input_ids, *, optimized=False, mask=None, cache=None, cached=False, profile=False
    ):
        import torch

        require(
            not self.model.training and input_ids and input_ids[0], "inactive or empty CPU input"
        )
        width = len(input_ids[0])
        require(all(len(row) == width for row in input_ids), "unpadded CPU batch")
        span = width
        if cache is not None:
            require(mask is not None and len(mask) > 0, "cached CPU forward requires full mask")
            span = len(mask[0])
            require(span > width, "missing CPU history in mask")
        if mask is not None:
            require(
                len(mask) == len(input_ids) and all(len(row) == span for row in mask),
                "invalid CPU mask shape",
            )
        _reserve(self.model.config, len(input_ids), width, span, low_peak=self.low_peak)
        batch = torch.tensor(input_ids, dtype=torch.long, device="cpu")
        require(batch.ndim == 2 and 0 < batch.shape[1] <= self.limit, "invalid CPU input length")
        options = dict(input_ids=batch, use_cache=cached)
        if mask is not None:
            options["attention_mask"] = torch.tensor(mask, dtype=torch.long, device="cpu")
        if cache is not None:
            options["past_key_values"] = cache
        handles = self._hooks() if profile else []
        try:
            with torch.inference_mode():
                if self.low_peak:
                    last, out = _bounded(self.model, options, optimized, span)
                else:
                    out = self.model(**options, logits_to_keep=1 if optimized else 0)
                    require(
                        out.logits.shape[1] == (1 if optimized else batch.shape[1]),
                        "inactive logits selection",
                    )
                    last = out.logits[:, -1, :].clone()
                require(
                    last.device.type == "cpu" and torch.isfinite(last).all().item(),
                    "nonfinite or non-CPU logits",
                )
                return last, out.past_key_values if cached else None
        finally:
            for handle in handles:
                handle.remove()

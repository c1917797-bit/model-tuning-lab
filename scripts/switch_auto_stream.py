"""Short, unpadded Qwen3.5 text diagnostics, using local weights and FP32 CPU math only.

No decoder, vision, MTP or cache backend is installed. Measurements include local reads
and validation. They are unsuitable for service performance or deployment decisions.
"""

import math
import os
from pathlib import Path
from time import perf_counter_ns

import switch_checkpoint as checkpoint
from switch_trial import digest, require
import switch_weight_files as files


BLOCK_BYTES = 16 << 20  # Per expanded FP32 weight block, not a bound on total RSS.
MAX_BATCH = 16
MAX_LENGTH = 512
MAX_TOKENS = 1024


def _validate(config):
    """Only the dense hybrid block with split GDN inputs and a gated query."""
    text = config.get("text_config", config)
    require(
        text.get("model_type") == "qwen3_5_text"
        and "full_attention" in text["layer_types"]
        and "linear_attention" in text["layer_types"]
        and text.get("hidden_act") == "silu"
        and text.get("attn_output_gate") is True
        and text.get("output_gate_type", "swish") == "swish"
        and text.get("attention_bias", False) is False
        and text.get("tie_word_embeddings", False) is False
        and text.get("mamba_ssm_dtype", "float32") == "float32"
        and all(
            not src.get(key)
            for src in (config, text)
            for key in (
                "sliding_window",
                "use_sliding_window",
                "rope_scaling",
                "mlp_bias",
                "layer_scale",
                "num_experts",
                "auto_map",
            )
        ),
        "unsupported CPU hybrid text configuration",
    )
    for key in (
        "hidden_act",
        "rms_norm_eps",
        "partial_rotary_factor",
        "rope_parameters",
        "mamba_ssm_dtype",
        "output_gate_type",
    ):
        require(key not in config or config[key] == text.get(key), "conflicting text settings")
    bounds = dict(
        hidden_size=8192,
        intermediate_size=32768,
        num_hidden_layers=128,
        num_attention_heads=32,
        head_dim=256,
        linear_num_value_heads=64,
        linear_conv_kernel_dim=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        vocab_size=300000,
    )
    require(
        all(type(text.get(k)) is int and 0 < text[k] <= n for k, n in bounds.items()),
        "unsupported CPU activation dimensions",
    )
    eps = text.get("rms_norm_eps")
    require(type(eps) in (float, int) and 0 < eps < 1, "invalid normalization epsilon")
    rope = text.get("rope_parameters")
    require(
        isinstance(rope, dict)
        and rope.get("rope_type") == "default"
        and rope.keys()
        <= {
            "rope_type",
            "rope_theta",
            "partial_rotary_factor",
            "mrope_interleaved",
            "mrope_section",
        },
        "unsupported RoPE",
    )
    part = rope.get("partial_rotary_factor", text.get("partial_rotary_factor"))
    theta = rope.get("rope_theta")
    require(
        type(theta) in (int, float)
        and 1 < theta <= 1e12
        and type(part) in (int, float)
        and 0 < part <= 1
        and all(s.get("rope_theta", theta) == theta for s in (text, config))
        and text.get("partial_rotary_factor", part) == part,
        "inconsistent RoPE",
    )
    width = part * text["head_dim"]
    require(width > 0 and width % 2 == 0, "unsupported rotary width")
    if "mrope_section" in rope:
        sections = rope["mrope_section"]
        require(
            type(sections) is list
            and len(sections) == 3
            and all(type(n) is int and n > 0 for n in sections)
            and sum(sections) * 2 == width,
            "invalid text RoPE sections",
        )
    return text, int(width), theta


def _locations(root, entries):
    """Read offsets only after the full inventory has checked index, layout and hashes."""
    table = {}
    for name in sorted(entries.keys() - {files.INDEX}):
        size = entries[name][2] - 8
        with files._reader(root / name, entries[name]) as f:
            length = int.from_bytes(f.read(8), "little")
            require(0 < length <= min(files.MAX_JSON, size), "invalid shard header")
            header = files._object(f.read(length))
            for start, _, key, _ in files._layout(header, size - length):
                require(key not in table, "ambiguous weight")
                row = header[key]
                table[key] = (name, 8 + length + start, row["shape"], row["dtype"])
    return table


class Model:
    """Sequential CPU prefill on a trusted local directory, immutable throughout the run."""

    def __init__(self, root, manifest):
        import torch

        require(torch.__version__.endswith("+cpu"), "CPU torch required")
        require(not os.fspath(root).startswith(("//", "\\\\")), "local weights required")
        require(
            isinstance(manifest, dict)
            and manifest.get("architecture") in ("qwen3_5", "qwen3_5_text")
            and manifest.get("dtype") in ("FP32", "BF16"),
            "unsupported CPU inventory",
        )
        self.root = Path(os.path.abspath(root))
        self.entries = files._inventory(self.root)
        meta, hashes = checkpoint._read(self.root)
        config = meta["config.json"]
        require(hashes["config.json"] == manifest.get("config_sha256"), "changed config")
        # A caller's inventory contains hashes, but no open files or trusted offsets.
        require(digest(checkpoint.inventory(self.root)) == digest(manifest), "inventory drift")
        self.text, self.width, self.theta = _validate(config)
        self.forbidden = {
            src.get(key)
            for src in (config, self.text, config.get("vision_config") or {})
            for key in (
                "pad_token_id",
                "image_token_id",
                "video_token_id",
                "vision_start_token_id",
                "vision_end_token_id",
                "vision_token_id",
            )
        }
        self.table = _locations(self.root, self.entries)
        self.prefix = (
            "model." if "model.embed_tokens.weight" in self.table else "model.language_model."
        )
        require(files._inventory(self.root) == self.entries, "changed local weights")
        self.last_profile_ns = {}
        self.last_weight_chunk_bytes = self.last_projection_rows = 0

    def _read(self, f, key, start, count):
        import torch

        _, offset, shape, code = self.table[key]
        width = math.prod(shape[1:])
        n = count * width * 4
        require(n <= BLOCK_BYTES and 0 <= start < start + count <= shape[0], "invalid weight block")
        self.last_weight_chunk_bytes = max(self.last_weight_chunk_bytes, n)
        stride = width * files.FORMATS[code][0]
        f.seek(offset + start * stride)
        raw = bytearray(count * stride)
        require(f.readinto(raw) == len(raw), "short weight read")
        dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[code]
        block = torch.frombuffer(raw, dtype=dtype).view(count, *shape[1:]).float()
        require(torch.isfinite(block).all().item(), "nonfinite text weights")
        return block

    def _open(self, key):
        name = self.table[key][0]
        return files._reader(self.root / name, self.entries[name])

    def _small(self, key):
        with self._open(key) as f:
            return self._read(f, key, 0, self.table[key][2][0])

    def _embed(self, ids):
        import torch

        key = self.prefix + "embed_tokens.weight"
        with self._open(key) as f:
            flat = torch.cat([self._read(f, key, i, 1) for row in ids for i in row])
        return flat.view(len(ids), len(ids[0]), -1)

    def _linear(self, x, key, *, head=False):
        import torch

        rows, cols = self.table[key][2]
        # Limit the temporary projection too, even for a small hidden dimension.
        chunk = BLOCK_BYTES // (4 * max(cols, x.shape[0] * x.shape[1]))
        require(chunk > 0, "projection too large")
        result = x.new_empty((x.shape[0], rows) if head else (*x.shape[:-1], rows))
        if head:
            self.last_projection_rows = x.shape[0] * x.shape[1]
        with self._open(key) as f:
            for start in range(0, rows, chunk):
                count = min(chunk, rows - start)
                y = torch.nn.functional.linear(x, self._read(f, key, start, count))
                if head:
                    require(torch.isfinite(y).all().item(), "nonfinite logits")
                    y = y[:, -1]
                result[..., start : start + count] = y
        return result

    def _norm(self, x, name, *, centered=True):
        weight = self._small(name + ".weight")
        normed = x * (x.square().mean(-1, keepdim=True) + self.text["rms_norm_eps"]).rsqrt()
        return normed * (1 + weight if centered else weight)

    def _rotary(self, x):
        import torch

        # Text positions coincide on all three mRoPE axes. No visual embeddings here.
        inv = 1.0 / (
            self.theta ** (torch.arange(0, self.width, 2, dtype=torch.float32) / self.width)
        )
        phase = torch.outer(torch.arange(x.shape[1], dtype=torch.float32), inv)[None, :, None, :]
        c, s = phase.cos(), phase.sin()
        a, b = x[..., : self.width].chunk(2, dim=-1)
        return torch.cat((a * c - b * s, b * c + a * s, x[..., self.width :]), dim=-1)

    def _full(self, x, p):
        import torch.nn.functional as F

        heads, kv = self.text["num_attention_heads"], self.text["num_key_value_heads"]
        d = self.text["head_dim"]
        b, s, _ = x.shape
        q, gate = self._linear(x, p + "q_proj.weight").view(b, s, heads, d * 2).chunk(2, dim=-1)
        k = self._linear(x, p + "k_proj.weight").view(b, s, kv, d)
        v = self._linear(x, p + "v_proj.weight").view(b, s, kv, d)
        q = self._rotary(self._norm(q, p + "q_norm"))
        k = self._rotary(self._norm(k, p + "k_norm"))
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.repeat_interleave(heads // kv, dim=2).transpose(1, 2),
            v.repeat_interleave(heads // kv, dim=2).transpose(1, 2),
            is_causal=True,
        )
        return self._linear((out.transpose(1, 2) * gate.sigmoid()).flatten(2), p + "o_proj.weight")

    def _gdn(self, x, p):
        import torch.nn.functional as F

        kh, vh = self.text["linear_num_key_heads"], self.text["linear_num_value_heads"]
        kd, vd = self.text["linear_key_head_dim"], self.text["linear_value_head_dim"]
        b, s, _ = x.shape
        packed = self._linear(x, p + "in_proj_qkv.weight")
        convolved = F.conv1d(
            packed.transpose(1, 2),
            self._small(p + "conv1d.weight"),
            groups=packed.shape[-1],
            padding=self.text["linear_conv_kernel_dim"] - 1,
        )
        q, k, v = (
            F.silu(convolved[:, :, :s]).transpose(1, 2).split([kh * kd, kh * kd, vh * vd], dim=-1)
        )

        def unit(t):
            t = t.reshape(b, s, kh, kd)
            t = t * (t.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
            return t.repeat_interleave(vh // kh, dim=2)

        q, k, v = unit(q) * (kd**-0.5), unit(k), v.reshape(b, s, vh, vd)
        beta = self._linear(x, p + "in_proj_b.weight").sigmoid()
        dt = F.softplus(self._linear(x, p + "in_proj_a.weight") + self._small(p + "dt_bias"))
        decay = (-self._small(p + "A_log").exp() * dt).exp()
        state = x.new_zeros(b, vh, kd, vd)
        out = x.new_empty(b, s, vh, vd)
        for i in range(s):
            state.mul_(decay[:, i, :, None, None])
            key = k[:, i].unsqueeze(-1)
            delta = (v[:, i] - (state * key).sum(-2)) * beta[:, i, :, None]
            state.add_(key * delta.unsqueeze(-2))
            out[:, i] = (state * q[:, i].unsqueeze(-1)).sum(-2)
        z = self._linear(x, p + "in_proj_z.weight").view_as(out)
        gated = self._norm(out, p + "norm", centered=False) * F.silu(z)
        return self._linear(gated.flatten(2), p + "out_proj.weight")

    def _mlp(self, x, p):
        import torch.nn.functional as F

        gate = F.silu(self._linear(x, p + "gate_proj.weight"))
        gate.mul_(self._linear(x, p + "up_proj.weight"))
        return self._linear(gate, p + "down_proj.weight")

    def forward(self, input_ids, *, optimized=False):
        """Return [batch, vocabulary] last-position logits. Never keep a KV cache."""
        import torch

        self.last_profile_ns = {}
        self.last_weight_chunk_bytes = self.last_projection_rows = 0
        require(
            type(optimized) is bool and not torch.is_autocast_enabled("cpu"),
            "expected boolean projection mode and FP32 CPU execution",
        )
        require(
            type(input_ids) is list
            and 0 < len(input_ids) <= MAX_BATCH
            and type(input_ids[0]) is list,
            "expected a short CPU batch",
        )
        length = len(input_ids[0])
        require(
            0 < length <= min(MAX_LENGTH, self.text["max_position_embeddings"])
            and length * len(input_ids) <= MAX_TOKENS
            and all(
                type(row) is list
                and len(row) == length
                and all(
                    type(i) is int and 0 <= i < self.text["vocab_size"] and i not in self.forbidden
                    for i in row
                )
                for row in input_ids
            ),
            "expected short unpadded text token ids",
        )
        require(files._inventory(self.root) == self.entries, "changed local weights")
        profile = {}
        with torch.inference_mode(), torch.device("cpu"):
            start = perf_counter_ns()
            x = self._embed(input_ids)
            profile["embedding"] = perf_counter_ns() - start
            for i, kind in enumerate(self.text["layer_types"]):
                start = perf_counter_ns()
                p = self.prefix + f"layers.{i}."
                normed = self._norm(x, p + "input_layernorm")
                x += (
                    self._gdn(normed, p + "linear_attn.")
                    if kind == "linear_attention"
                    else self._full(normed, p + "self_attn.")
                )
                profile[kind] = profile.get(kind, 0) + perf_counter_ns() - start
                start = perf_counter_ns()
                x += self._mlp(self._norm(x, p + "post_attention_layernorm"), p + "mlp.")
                require(torch.isfinite(x).all().item(), "nonfinite hidden state")
                profile["mlp"] = profile.get("mlp", 0) + perf_counter_ns() - start
            start = perf_counter_ns()
            x = self._norm(x, self.prefix + "norm")
            profile["final_norm"] = perf_counter_ns() - start
            start = perf_counter_ns()
            logits = self._linear(x[:, -1:] if optimized else x, "lm_head.weight", head=True)
            profile["lm_head"] = perf_counter_ns() - start
        require(files._inventory(self.root) == self.entries, "changed local weights")
        self.last_profile_ns = profile
        return logits

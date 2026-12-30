"""Reconstruct logical cache tensors from one ordered TP group. Import has no device effects."""

import hashlib
from pathlib import Path


_FULL = ("num_key_value_heads", "head_dim")
_LINEAR = (
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_conv_kernel_dim",
)


def code_pin():
    path = Path(__file__)
    data = path.read_bytes() if path.is_file() else __loader__.get_data(__file__)
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _validate(layout):
    _check(
        type(layout) is dict
        and layout.keys() == {"tp", "dtype", *_FULL, *_LINEAR}
        and layout["dtype"] in ("BF16", "FP16", "FP32")
        and all(type(layout[k]) is int and layout[k] > 0 for k in ("tp", *_FULL))
        and all(type(layout[k]) is int and layout[k] >= 0 for k in _LINEAR),
        "invalid TP state layout",
    )
    tp, heads = layout["tp"], layout["num_key_value_heads"]
    _check(not (heads % tp and tp % heads), "uneven KV sharding or replication")
    if any(layout[k] for k in _LINEAR):
        keys, values = (layout[k] for k in _LINEAR[:2])
        _check(
            all(layout[k] for k in _LINEAR) and keys % tp == values % tp == values % keys == 0,
            "uneven or incomplete linear head groups",
        )


def make_layout(case):
    """Freeze model dimensions and TP degree. No dependence on tensor values or a live runtime."""
    cfg, model = case["baseline"], case["model"]
    dims = model["structure"]
    _check(
        all(type(cfg.get(k, 1)) is int and cfg.get(k, 1) == 1 for k in ("dp", "pp")),
        "only a single tensor-parallel group is supported",
    )
    linear = dims.get("linear_layers", 0) or "linear_attention" in model.get("layer_types", ())
    layout = dict(
        tp=cfg.get("tp"),
        dtype=model.get("dtype"),
        **{k: dims.get(k) for k in _FULL},
        **{k: dims.get(k, 0) for k in _LINEAR},
    )
    _validate(layout)
    _check(not linear or layout["linear_num_key_heads"], "missing linear state dimensions")
    if "num_attention_heads" in dims:
        query = dims["num_attention_heads"]
        _check(
            type(query) is int
            and query > 0
            and query % layout["tp"] == query % layout["num_key_value_heads"] == 0,
            "uneven query head groups",
        )
    return layout


def _full(shards, layout):
    import torch

    tp, heads = layout["tp"], layout["num_key_value_heads"]
    seq = shards[0]["key"].size(2)
    shape = (1, max(1, heads // tp), seq, layout["head_dim"])
    _check(
        1 <= seq <= 512 + 16 and all(t.shape == shape for row in shards for t in row.values()),
        "inconsistent short-probe K/V heads, length or head width",
    )
    # Each contiguous group of replicas owns one KV head. Equality of floating point
    # values alone misses a changed sign bit on zero, which would change the trace.
    copies = max(1, tp // heads)
    output = {}
    for role in ("key", "value"):
        if copies > 1:
            for i, row in enumerate(shards):
                if i % copies:
                    base = shards[i - i % copies][role]
                    _check(
                        torch.equal(
                            base.contiguous().view(torch.uint8),
                            row[role].contiguous().view(torch.uint8),
                        ),
                        f"inconsistent {role} replica at TP rank {i}",
                    )
        output[role] = torch.cat([s[role] for s in shards[::copies]], dim=1).contiguous()
    return output


def _linear(shards, layout):
    import torch

    keys, values, kd, vd, kernel = (layout[k] for k in _LINEAR)
    _check(keys > 0, "missing linear head groups")
    k = keys // layout["tp"]
    v = values // layout["tp"]
    widths = (k * kd, k * kd, v * vd)
    history = shards[0]["conv"].size(2)
    _check(
        history > 0
        and history in (kernel, kernel - 1)
        and all(
            s["conv"].shape == (1, sum(widths), history) and s["recurrent"].shape == (1, v, kd, vd)
            for s in shards
        ),
        "inconsistent convolution channels, history or recurrent shape",
    )
    # A direct rank-wise cat gives Q0,K0,V0,Q1,K1,V1,... of the right size but
    # the wrong meaning. Collect all Q, then K, then V in logical head order.
    sections = [row["conv"].split(widths, dim=1) for row in shards]
    conv = torch.cat([part for role in zip(*sections) for part in role], dim=1)
    recurrent = torch.cat([s["recurrent"] for s in shards], dim=1)
    return dict(conv=conv.contiguous(), recurrent=recurrent.contiguous())


def merge(shards, *, layout, kind):
    """Merge selected CPU slices in verified group-rank order, never whole backing pages."""
    import torch

    _validate(layout)
    _check(kind in ("full_attention", "linear_attention"), "unknown TP state kind")
    full = kind == "full_attention"
    roles = {"key": 4, "value": 4} if full else {"conv": 3, "recurrent": 4}
    _check(
        type(shards) in (tuple, list)
        and len(shards) == layout["tp"]
        and all(type(s) is dict and s.keys() == roles.keys() for s in shards),
        "incomplete TP group or wrong cache roles",
    )
    dtype = {"FP16": torch.float16, "BF16": torch.bfloat16, "FP32": torch.float32}[layout["dtype"]]
    for role, ndim in roles.items():
        for i, row in enumerate(shards):
            t = row[role]
            _check(
                isinstance(t, torch.Tensor)
                and t.device.type == "cpu"
                and t.layout == torch.strided
                and t.ndim == ndim
                and t.dtype == shards[0][role].dtype
                and (t.dtype == dtype or role == "recurrent" and t.dtype == torch.float32)
                and torch.isfinite(t).all().item(),
                f"invalid {role} tensor at TP rank {i}",
            )
    with torch.no_grad():
        return _full(shards, layout) if full else _linear(shards, layout)

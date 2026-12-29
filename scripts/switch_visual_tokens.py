"""Qwen3-VL post-processor grid accounting for offline planning. No media or model I/O."""

import switch_vision_layout as layout


_BYTES = {"BF16": 2, "FP16": 2, "FP32": 4}
_LIMIT = (1 << 31) - 1
_MAX_ITEMS = 256


def _check(ok, field):
    if not ok:
        raise ValueError("invalid visual workload: " + field)


def _count(value, field):
    _check(type(value) is int and 1 <= value <= _LIMIT, field)
    return value


def _grid(kind, grid, merge):
    _check(kind in ("image", "video"), "kind")
    _check(type(grid) is list and len(grid) == 3, "grid_thw")
    t, h, w = (_count(d, "grid_thw") for d in grid)
    _check(kind != "image" or t == 1, "image temporal grid must be one")
    _check(h % merge == w % merge == 0, "height and width must both divide into merge groups")
    patches = _count(t * h * w, "patch count")
    return dict(
        kind=kind,
        grid_thw=[t, h, w],
        patches=patches,
        frames=t,
        tokens=t * (h // merge) * (w // merge),
    )


def item_tokens(vision, kind, grid_thw):
    """Count merged positions for one processed item, excluding wrapper and timestamp text."""
    _check(type(vision) is dict, "vision_config")
    layout.expected(vision, vision.get("out_hidden_size"))
    return _grid(kind, grid_thw, vision["spatial_merge_size"])["tokens"]


def _workspace(v, size, patches, positions, area):
    """Per-request planning reserve. Eager attention splits by temporal grid slice."""
    width = v["hidden_size"]
    heads = v["num_heads"]
    flat = v["in_channels"] * v["temporal_patch_size"] * v["patch_size"] ** 2
    merged = width * v["spatial_merge_size"] ** 2
    # Budget one block at a time, keeping DeepStack features for the language decoder.
    # Attention includes QKV, rotated Q/K, output, and a dense score/softmax working set.
    stages = dict(
        attention=6 * patches * width * size + (2 * size + 4) * heads * area**2,
        mlp=patches * (width + 2 * v["intermediate_size"]) * size,
        merger=2 * positions * merged * size,
    )
    parts = dict(
        packed_pixels=patches * flat * 4,
        patch_embeddings=patches * width * size,
        rotary=2 * patches * (width // heads) * 4,
        visual_embeddings=positions * v["out_hidden_size"] * size,
        deepstack=len(v["deepstack_visual_indexes"]) * positions * v["out_hidden_size"] * size,
        peak_stage=max(stages.values()),
    )
    return parts, stages


def _row(workload, v, size):
    declaration = workload["vision"]
    _check(type(declaration) is dict and set(declaration) == {"text_tokens", "items"}, "vision")
    text = _count(declaration["text_tokens"], "text_tokens")
    raw = declaration["items"]
    _check(type(raw) is list and 1 <= len(raw) <= _MAX_ITEMS, "items")
    items = []
    for item in raw:
        _check(type(item) is dict and set(item) == {"kind", "grid_thw", "tokens"}, "item")
        entry = _grid(item["kind"], item["grid_thw"], v["spatial_merge_size"])
        _check(_count(item["tokens"], "item tokens") == entry["tokens"], "item token mismatch")
        items.append(entry)
    positions = sum(item["tokens"] for item in items)
    total = _count(workload.get("input_tokens"), "input_tokens")
    _check(text + positions == total, "expanded input_tokens mismatch")
    batch = _count(workload.get("batch"), "batch")
    patches = sum(item["patches"] for item in items)
    _count(patches * batch, "batched patch count")
    area = max(item["patches"] // item["frames"] for item in items)
    parts, stages = _workspace(v, size, patches, positions, area)
    workspace = sum(parts.values())
    _check(workspace * batch < 1 << 63, "workspace byte count")
    return dict(
        text_tokens=text,
        visual_tokens=positions,
        patches=patches,
        frames=sum(item["frames"] for item in items),
        items=items,
        workspace_bytes=workspace,
        batch_workspace_bytes=batch * workspace,
        workspace_parts=parts,
        workspace_stage_bytes=stages,
    )


def inspect(case):
    """Return one per-request estimate per visual cohort. Preserve text-only behavior."""
    _check(type(case) is dict, "case")
    loads = case.get("workloads")
    _check(type(loads) is list and 1 <= len(loads) <= 256, "workloads")
    _check(all(type(w) is dict for w in loads), "workload")
    if not any("vision" in w for w in loads):
        return None
    model = case.get("model")
    _check(type(model) is dict and type(model.get("structure")) is dict, "model structure")
    v = model.get("vision_config")
    layout.expected(v, model["structure"].get("hidden_size"))
    dtype = model.get("dtype")
    _check(type(dtype) is str and dtype in _BYTES, "model dtype")
    return [_row(w, v, _BYTES[dtype]) if "vision" in w else None for w in loads]

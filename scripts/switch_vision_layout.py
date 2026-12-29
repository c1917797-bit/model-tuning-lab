"""Unprefixed Qwen3-VL 4.57.6 vision state shapes. No model or checkpoint imports."""

from math import isqrt, prod


MODEL_SHA256 = "dd63ed3b124232735b3dca1bfa28f9d6b0d3f7182afcb75dde8f3e724b2b22da"
CONFIG_SHA256 = "177fd0a4dc1b08307c08ca72cf26b8d7dc028ab6ab5975bf650fc14ab8132a83"
MAX_DEPTH = 4096
MAX_DIM = (1 << 31) - 1


def _positive(value, key):
    if type(value) is not int or not 1 <= value <= MAX_DIM:
        raise ValueError("missing or invalid vision dimension " + key)
    return value


def expected(vision, hidden):
    """Return storage shapes only. The caller must independently verify model identity."""
    if type(vision) is not dict:
        raise ValueError("need a vision_config object")
    depth = _positive(vision.get("depth"), "depth")
    width = _positive(vision.get("hidden_size"), "hidden_size")
    intermediate = _positive(vision.get("intermediate_size"), "intermediate_size")
    heads = _positive(vision.get("num_heads"), "num_heads")
    channels = _positive(vision.get("in_channels"), "in_channels")
    patch = _positive(vision.get("patch_size"), "patch_size")
    temporal = _positive(vision.get("temporal_patch_size"), "temporal_patch_size")
    merge = _positive(vision.get("spatial_merge_size"), "spatial_merge_size")
    merged = _positive(width * merge**2, "merged width")
    positions = _positive(vision.get("num_position_embeddings"), "num_position_embeddings")
    output = _positive(vision.get("out_hidden_size"), "out_hidden_size")
    if output != _positive(hidden, "text hidden_size"):
        raise ValueError("vision output must match text hidden_size")
    if width % (4 * heads):
        raise ValueError("two-axis rotary attention requires head width divisible by four")
    if isqrt(positions) ** 2 != positions:
        raise ValueError("need a square learned vision position table")
    indexes = vision.get("deepstack_visual_indexes")
    if (
        depth > MAX_DEPTH
        or type(indexes) is not list
        or len(indexes) > depth
        or any(type(i) is not int or not 0 <= i < depth for i in indexes)
        or any(a >= b for a, b in zip(indexes, indexes[1:]))
    ):
        raise ValueError("invalid vision depth or deepstack_visual_indexes")
    for key, value in (
        ("num_hidden_layers", depth),
        ("num_attention_heads", heads),
        ("head_dim", width // heads),
        ("num_channels", channels),
        ("merge_size", merge),
        ("attention_bias", True),
        ("qkv_bias", True),
        ("mlp_bias", True),
        ("use_postshuffle_norm", False),
        ("load_in_4bit", False),
        ("load_in_8bit", False),
    ):
        if key in vision and (type(vision[key]) is not type(value) or vision[key] != value):
            raise ValueError("conflicting vision setting " + key)
    for key in (
        "auto_map",
        "quantization_config",
        "compression_config",
        "quantize_config",
        "quant_method",
    ):
        if vision.get(key) is not None:
            raise ValueError("unsupported vision implementation or storage " + key)

    shapes = {}

    def parameter(name, *dims):
        if any(d > MAX_DIM for d in dims) or prod(dims) * 4 >= 1 << 63:
            raise ValueError("oversized vision tensor " + name)
        shapes[name] = list(dims)

    def affine(name, rows, *inputs):
        parameter(name + ".weight", rows, *inputs)
        parameter(name + ".bias", rows)

    def merger(name, norm):
        affine(name + ".norm", norm)
        affine(name + ".linear_fc1", merged, merged)
        affine(name + ".linear_fc2", output, merged)

    affine("patch_embed.proj", width, channels, temporal, patch, patch)
    parameter("pos_embed.weight", positions, width)
    merger("merger", width)
    for i in range(depth):
        prefix = f"blocks.{i}."
        affine(prefix + "norm1", width)
        affine(prefix + "norm2", width)
        affine(prefix + "attn.qkv", 3 * width, width)
        affine(prefix + "attn.proj", width, width)
        affine(prefix + "mlp.linear_fc1", intermediate, width)
        affine(prefix + "mlp.linear_fc2", width, intermediate)
    # State keys count the selected stages, not their absolute block indices.
    for i in range(len(indexes)):
        merger(f"deepstack_merger_list.{i}", merged)
    return shapes

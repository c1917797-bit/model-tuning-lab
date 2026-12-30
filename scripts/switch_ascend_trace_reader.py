"""Read the current V1 worker's short, eager text request. No hooks or runtime imports on load."""

from copy import deepcopy
import hashlib
from importlib.metadata import version
import json
from pathlib import Path


def code_pin():
    path = Path(__file__)
    data = path.read_bytes() if path.is_file() else __loader__.get_data(__file__)
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _context():
    from vllm.forward_context import get_forward_context

    return get_forward_context()


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _indices(tensor, size):
    import torch

    _check(
        isinstance(tensor, torch.Tensor)
        and tensor.dtype in (torch.int32, torch.int64)
        and tensor.numel() == size,
        "expected native integral indices",
    )
    return tensor.reshape(-1).tolist()


def _layers(model):
    return tuple(getattr(model, "language_model", model).model.layers)


def _binding(layer, kind, i):
    _check(layer.layer_type == kind, "layer kind mismatch")
    if kind == "linear_attention":
        module = layer.linear_attn
        key = module.prefix
    else:
        _check(kind == "full_attention", "unknown attention layout")
        module = layer.self_attn.attn
        key = module.layer_name
    _check(type(key) is str and f".layers.{i}." in "." + key, "different cache layer")
    return module, key


def _group(groups, key):
    indices = [j for j, g in enumerate(groups) for name in g.layer_names if name == key]
    _check(len(indices) == 1, "layer must have a unique scheduler group")
    return indices[0]


def _arena(module, device):
    import torch

    cache = module.kv_cache
    _check(len(cache) == 2, "expected separate native state pairs")
    a, b = cache
    identity = []
    for t in (a, b):
        _check(
            isinstance(t, torch.Tensor)
            and t.device == device
            and t.layout == torch.strided
            and t.ndim in (3, 4)
            and t.numel() > 0
            and t.stride(0) >= t.numel() // t.shape[0]
            and t[0].is_contiguous(),
            "need non-overlapping native cache rows",
        )
        identity.append((t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype))
    _check(
        a.data_ptr() != b.data_ptr() and a.shape[0] == b.shape[0], "aliased or unequal cache arenas"
    )
    return a, b, identity


def _attention(key, value, meta, blocks, block_size, runner_slots, start, width, layout, history):
    import torch

    heads = max(1, layout["num_key_value_heads"] // layout["tp"])
    _check(
        key.ndim == 4
        and key.shape == value.shape
        and key.shape[2:] == (heads, layout["head_dim"])
        and key.dtype == value.dtype == torch.bfloat16
        and type(block_size) is int
        and block_size > 0
        and block_size % key.shape[1] == 0,
        "unsupported KV dtype, page size or TP head geometry",
    )
    total = start + width
    page_size = key.shape[1]
    count = (total + page_size - 1) // page_size
    factor = block_size // page_size
    table = meta.block_tables
    _check(
        len(blocks) >= (total + block_size - 1) // block_size
        and isinstance(table, torch.Tensor)
        and table.device == key.device
        and table.ndim == 2
        and table.shape[0] == 1
        and table.shape[1] >= count
        and isinstance(meta.slot_mapping, torch.Tensor)
        and meta.slot_mapping.device == key.device
        and meta.slot_mapping.ndim == 1
        and meta.slot_mapping.numel() >= width
        and isinstance(runner_slots, torch.Tensor)
        and runner_slots.device == key.device
        and runner_slots.ndim == 1,
        "missing request pages or ambiguous kernel table",
    )
    pages = _indices(table[0, :count], count)
    _check(
        len(set(pages)) == count
        and all(
            0 <= p < key.shape[0] and p == blocks[j // factor] * factor + j % factor
            for j, p in enumerate(pages)
        ),
        "scheduler and kernel pages disagree",
    )
    # A decode reports one new physical write. Earlier writes must already have been observed.
    writes = _indices(meta.slot_mapping, meta.slot_mapping.numel())
    _check(
        writes[:width] == _indices(runner_slots[:width], width)
        and all(s == -1 for s in writes[width:]),
        "runner and attention writes disagree or padding contains a write",
    )
    slots = history + tuple(writes[:width])
    _check(
        len(slots) == total
        and all(
            s == pages[j // page_size] * page_size + j % page_size for j, s in enumerate(slots)
        ),
        "missing or remapped KV writes",
    )
    return dict(key=key, value=value), slots, pages


def _linear(conv, ssm, meta, blocks, start, width, layout):
    import torch

    tp = layout["tp"]
    k = layout["linear_num_key_heads"] // tp
    v = layout["linear_num_value_heads"] // tp
    kd, vd = layout["linear_key_head_dim"], layout["linear_value_head_dim"]
    _check(
        conv.shape[1:] == (layout["linear_conv_kernel_dim"] - 1, 2 * k * kd + v * vd)
        and ssm.shape[1:] == (v, vd, kd)
        and conv.dtype == torch.bfloat16
        and ssm.dtype in (torch.bfloat16, torch.float32),
        "unknown physical Conv or recurrent axes",
    )
    _check(
        len(blocks) == 1
        and 0 <= blocks[0] < conv.shape[0]
        and meta.num_prefills == int(start == 0)
        and meta.num_decodes == int(start > 0)
        and meta.num_decode_tokens == int(start > 0)
        and meta.num_spec_decodes == meta.num_spec_decode_tokens == 0
        and meta.spec_sequence_masks is None,
        "expected one non-speculative state slot",
    )
    slot = blocks[0]
    state = meta.non_spec_state_indices_tensor
    _check(
        state.device == conv.device and _indices(state, 1) == [slot], "request and GDN slot differ"
    )
    if start == 0:
        cc = meta.non_spec_prefill_metadata.causal_conv1d
        _check(
            _indices(meta.prefill_state_indices, 1) == [slot]
            and meta.prefill_has_initial_state.numel() == cc.initial_state_mode.numel() == 1
            and meta.prefill_has_initial_state.item() == cc.initial_state_mode.item() == 0,
            "changed prefill slot or retained prefix",
        )
    else:
        cc = meta.non_spec_decode_metadata.causal_conv1d
    _check(
        _indices(cc.cache_indices, 1) == [slot]
        and _indices(cc.query_start_loc, 2)
        == _indices(meta.non_spec_query_start_loc, 2)
        == [0, width],
        "Conv and GDN do not own the same input span",
    )
    # Both are views. Transpose the square state even when dimensions happen to match.
    return dict(
        conv=conv.transpose(-1, -2),
        recurrent=ssm.transpose(-1, -2),
        slot=slot,
        state_index=int(state.item()),
    )


class Reader:
    """One reader per request, called after prefill and on both sides of each decode."""

    def __init__(self, worker, *, spec, request_id, layout):
        self.runner = runner = worker.model_runner
        self.model = runner.model
        self.layers = _layers(self.model)
        self.device = worker.device
        self.spec = deepcopy(spec)
        self.layout = deepcopy(layout)
        self.request_id = request_id
        cfg = runner.vllm_config
        pc = cfg.parallel_config
        _check(
            version("vllm") == "0.30.0+empty"
            and version("vllm-ascend") == "0.30.0"
            and cfg.model_config.enforce_eager is True
            and cfg.scheduler_config.async_scheduling is False
            and cfg.speculative_config is None
            and cfg.cache_config.enable_prefix_caching is False
            and cfg.cache_config.mamba_cache_mode in ("none", None)
            and pc.tensor_parallel_size == layout["tp"]
            and pc.pipeline_parallel_size
            == pc.data_parallel_size
            == pc.prefill_context_parallel_size
            == pc.decode_context_parallel_size
            == runner.dcp_size
            == 1
            and layout["dtype"] == "BF16"
            and type(request_id) is str
            and request_id
            and 0 < len(self.layers) == len(spec["layer_types"]),
            "need a reviewed synchronous eager BF16 TP group",
        )
        self.groups = runner.kv_cache_config.kv_cache_groups
        self.kernel_sizes = tuple(runner.kernel_block_sizes)
        self.bindings = []
        for i, (layer, kind) in enumerate(zip(self.layers, spec["layer_types"])):
            module, key = _binding(layer, kind, i)
            j = _group(self.groups, key)
            block_size = self.groups[j].kv_cache_spec.block_size
            self.bindings.append((module, key, j, block_size, _arena(module, self.device)[2]))
        self.cursor = 0
        self.history = {}
        self.pending = {}

    def _resident(self, start, width):
        runner, rid = self.runner, self.request_id
        batch = runner.input_batch
        layers = _layers(self.model)
        _check(
            runner.model is self.model
            and len(layers) == len(self.layers)
            and all(a is b for a, b in zip(layers, self.layers))
            and tuple(batch.req_ids) == (rid,)
            and batch.req_id_to_index == {rid: 0}
            and set(runner.requests) == {rid}
            and runner.kv_cache_config.kv_cache_groups is self.groups,
            "unexpected runner, group or resident request",
        )
        req = runner.requests[rid]
        ids = list(req.prompt_token_ids)
        _check(
            req.req_id == rid
            and len(req.block_ids) == len(self.groups)
            and len(ids) == self.spec["prompt_tokens"]
            and hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
            == self.spec["input_sha256"]
            and req.num_computed_tokens == batch.num_computed_tokens_cpu[0] == start
            and list(runner.query_start_loc.np[:2]) == [0, width],
            "request tokens or scheduler span changed",
        )
        return req

    def __call__(self, request_id, i, kind, length):
        cursor = self.cursor
        self.cursor = -1
        frame, index = divmod(cursor, len(self.layers))
        prompt = self.spec["prompt_tokens"]
        _check(
            request_id == self.request_id
            and 0 <= frame <= 2 * self.spec["decode_steps"]
            and type(i) is int
            and i == index
            and kind == self.spec["layer_types"][i]
            and type(length) is int
            and length == prompt + frame // 2,
            "wrong request, layer order or trace step",
        )
        before = bool(frame % 2)
        width = 1 if frame else prompt
        start = length + int(before) - width
        req = self._resident(start, width)
        module, key, j, block_size, identity = self.bindings[i]
        group = self.groups[j]
        context = _context()
        current_module, current_key = _binding(self.layers[i], kind, i)
        _check(
            not getattr(context, "capturing", False)
            and isinstance(context.attn_metadata, dict)
            and key in context.attn_metadata
            and _group(self.groups, key) == j
            and block_size == group.kv_cache_spec.block_size
            and current_module is module
            and current_key == key,
            "missing or changed native attention binding",
        )
        meta = context.attn_metadata[key]
        a, b, current = _arena(module, self.device)
        blocks = req.block_ids[j]
        _check(
            identity == current
            and meta.num_actual_tokens == width
            and type(blocks) in (tuple, list)
            and all(type(p) is int and p >= 0 for p in blocks),
            "cache storage, allocation or active width drift",
        )
        history = self.history.get(i, ())
        if kind == "full_attention":
            size = self.kernel_sizes[j]
            heads = max(1, self.layout["num_key_value_heads"] // self.layout["tp"])
            _check(
                type(size) is int
                and self.runner.kernel_block_sizes[j] == size
                and size > 0
                and heads != size
                and a.shape == b.shape
                and a.ndim == 4
                and a.shape[1:3] in ((size, heads), (heads, size)),
                "ambiguous or different kernel page geometry",
            )
            # HND stores the local head axis before positions. Only return a view.
            if a.shape[1] == heads:
                a, b = a.transpose(1, 2), b.transpose(1, 2)
            row, mapping, pages = _attention(
                a,
                b,
                meta,
                blocks,
                block_size,
                self.runner.input_batch.block_table[j].slot_mapping.gpu,
                start,
                width,
                self.layout,
                history,
            )
            row.update(
                block_ids=pages[: (length + a.shape[1] - 1) // a.shape[1]],
                slot_mapping=list(mapping[:length]),
            )
        else:
            row = _linear(a, b, meta, blocks, start, width, self.layout)
            mapping = (row["slot"],)
            _check(not history or history == mapping, "reassigned GDN slot")
        if before:
            self.pending[i] = mapping
        else:
            _check(
                frame == 0 or self.pending.pop(i, None) == mapping,
                "allocation changed inside forward",
            )
            self.history[i] = mapping
        self.cursor = cursor + 1
        return dict(request_id=request_id, layer=i, length=length, **row)

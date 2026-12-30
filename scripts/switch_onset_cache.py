"""First forced token on an isolated tiny Qwen3Next CPU cache.

Intervals include computation and dispatch. Logical slot bytes are neither
physical allocations nor memory traffic. No timing here is a benchmark.
"""

from copy import copy
from math import prod
import re
from time import perf_counter_ns

from switch_prefill_costs import _Trace
from switch_trial import digest, require


SLOTS = {
    "0.conv": ("conv_states", 0),
    "0.recurrent": ("recurrent_states", 0),
    "1.key": ("key_cache", 1),
    "1.value": ("value_cache", 1),
    "2.conv": ("conv_states", 2),
    "2.recurrent": ("recurrent_states", 2),
}
ORDER = (
    ("convolution", 0),
    ("recurrence", 0),
    ("kv_update", 1),
    ("convolution", 2),
    ("recurrence", 2),
)


def _shape(name, batch, length):
    if name.endswith(".conv"):
        return [batch, 544, 4]
    if name.endswith(".recurrent"):
        return [batch, 4, 8, 128]
    return [batch, 2, length, 8]


def _span(shape, stride, offset):
    require(
        type(stride) is list
        and len(stride) == len(shape)
        and all(type(x) is int and 0 <= x < 2**31 for x in stride)
        and type(offset) is int
        and 0 <= offset < 2**31,
        "bad slot stride or offset",
    )
    size = 1
    for step, count in sorted(zip(stride, shape)):
        if count > 1:
            require(step >= size, "overlapping or unsupported cache view")
            size += step * (count - 1)
    return size + offset


def _storage(x):
    return x.untyped_storage().data_ptr()


def _slots(cache):
    import torch
    from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextDynamicCache

    fields = {field for field, _ in SLOTS.values()}
    require(
        type(cache) is Qwen3NextDynamicCache
        and vars(cache).keys()
        == fields | {"layer_types", "transformer_layers", "last_linear_layer"}
        and cache.layer_types == ["linear_attention", "full_attention", "linear_attention"]
        and cache.transformer_layers == [1]
        and cache.last_linear_layer == 2
        and all(
            type(getattr(cache, field)) is list and len(getattr(cache, field)) == 3
            for field in fields
        )
        and all(
            getattr(cache, field)[i] is None
            for field in fields
            for i in range(3)
            if (field, i) not in SLOTS.values()
        ),
        "unknown Qwen3Next cache layout",
    )
    slots = {name: getattr(cache, field)[i] for name, (field, i) in SLOTS.items()}
    require(
        all(
            type(x) is torch.Tensor
            and x.device.type == "cpu"
            and x.dtype == torch.float32
            and x.layout == torch.strided
            and not x.requires_grad
            and not x.is_neg()
            for x in slots.values()
        )
        and slots["1.key"].ndim == 4,
        "incomplete or unsupported CPU cache",
    )
    batch, _, length, _ = slots["1.key"].shape
    require(
        batch in (1, 5, 8, 16)
        and 1 <= length <= 128
        and all(list(x.shape) == _shape(k, batch, length) for k, x in slots.items())
        and len({_storage(x) for x in slots.values()}) == len(slots),
        "aliased or invalid CPU cache shape",
    )
    return slots


def fingerprint(cache):
    """Digest logical FP32 values in row-major order separately from view metadata."""
    from switch_state_capture import fingerprint as tensor_fingerprint

    result = {}
    for key, x in _slots(cache).items():
        value = tensor_fingerprint(x)
        stride, offset = list(x.stride()), x.storage_offset()
        _span(value["shape"], stride, offset)
        result[key] = dict(value, dtype="float32", stride=stride, offset=offset)
    return result


def fork_cache(cache):
    """Copy the six views without inheriting mutable lists or copying unrelated padding."""
    import torch

    source = _slots(cache)
    result = copy(cache)
    for field in ("layer_types", "transformer_layers"):
        setattr(result, field, list(getattr(cache, field)))
    for field in {attr for attr, _ in SLOTS.values()}:
        setattr(result, field, [None] * 3)
    for name, x in source.items():
        field, index = SLOTS[name]
        stride, offset = list(x.stride()), x.storage_offset()
        size = _span(x.shape, stride, offset)
        require(size <= 4 * 1024**2, "oversized CPU diagnostic cache view")
        storage = torch.zeros(size, device="cpu", dtype=x.dtype)
        view = storage.as_strided(x.shape, stride, offset)
        view.copy_(x)
        getattr(result, field)[index] = view
    return result


class _Reads(_Trace):
    """Time selected real Python backends, binding inputs and returned slots by identity."""

    def __init__(self, model, hf, patched, cache, source):
        super().__init__(model, hf, patched)
        self.cache = cache
        self.source = source
        self.outputs = {}
        self.backend = {
            id(hf.Qwen3NextDynamicCache.update.__code__): "kv_update",
            id(hf.torch_causal_conv1d_update.__code__): "convolution",
            id(hf.torch_recurrent_gated_delta_rule.__code__): "recurrence",
        }

    def __call__(self, frame, event, arg):
        if event == "call":
            name = self.backend.get(id(frame.f_code))
            if name is None:
                return
            require(
                self.pending is None and len(self.events) < len(ORDER), "nested or extra cache call"
            )
            expected, layer = ORDER[len(self.events)]
            require(name == expected, "wrong CPU cache call order")
            args = frame.f_locals
            if name == "kv_update":
                require(
                    args["self"] is self.cache
                    and args["layer_idx"] == 1
                    and self.cache.key_cache[1] is self.source["1.key"]
                    and self.cache.value_cache[1] is self.source["1.value"],
                    "unexpected KV input",
                )
            elif name == "convolution":
                require(
                    args["conv_state"] is self.source[f"{layer}.conv"], "wrong convolution slot"
                )
            else:
                require(
                    args["initial_state"] is self.source[f"{layer}.recurrent"]
                    and args["output_final_state"] is True,
                    "wrong recurrent slot",
                )
            self.pending = frame
            self.start = perf_counter_ns() - self.origin
        elif event == "return" and frame is self.pending:
            stop = perf_counter_ns() - self.origin
            name, layer = ORDER[len(self.events)]
            self.pending = None
            self.events.append(dict(name=name, layer=layer, start_ns=self.start, end_ns=stop))
            if arg is not None:
                if name == "kv_update":
                    self.outputs["1.key"], self.outputs["1.value"] = arg
                elif name == "recurrence":
                    self.outputs[f"{layer}.recurrent"] = arg[1]


def _layout(snapshot, batch, length):
    require(type(snapshot) is dict and snapshot.keys() == SLOTS.keys(), "missing cache slots")
    for name, value in snapshot.items():
        shape = _shape(name, batch, length)
        require(
            type(value) is dict
            and value.keys() == {"shape", "dtype", "stride", "offset", "sha256"}
            and type(value["shape"]) is list
            and all(type(x) is int for x in value["shape"])
            and value["shape"] == shape
            and value["dtype"] == "float32"
            and type(value["sha256"]) is str
            and re.fullmatch("[0-9a-f]{64}", value["sha256"]),
            "bad cache fingerprint",
        )
        _span(shape, value["stride"], value["offset"])


def _report(batch, patched, before, after, wall_ns, events):
    _layout(before, batch, 16)
    _layout(after, batch, 17)
    require(
        type(wall_ns) is int
        and 0 < wall_ns < 2**63
        and type(events) is list
        and len(events) == len(ORDER),
        "bad cache timing or count",
    )
    calls = dict.fromkeys((k for k, _ in ORDER), 0)
    elapsed = calls.copy()
    prev = 0
    for row, (name, layer) in zip(events, ORDER):
        require(
            type(row) is dict
            and row.keys() == {"name", "layer", "start_ns", "end_ns"}
            and row["name"] == name
            and type(row["layer"]) is int
            and row["layer"] == layer
            and type(row["start_ns"]) is type(row["end_ns"]) is int
            and prev <= row["start_ns"] < row["end_ns"] <= wall_ns,
            "wrong cache callback or overlapping interval",
        )
        prev = row["end_ns"]
        calls[name] += 1
        elapsed[name] += prev - row["start_ns"]
    elapsed["other"] = wall_ns - sum(elapsed.values())
    updates = {}
    in_place, replaced = [], []
    for key in SLOTS:
        a, b = before[key], after[key]
        same = key.endswith(".conv")
        if same:
            require(
                a["stride"] == b["stride"] and a["offset"] == b["offset"], "changed in-place view"
            )
        (in_place if same else replaced).append(key)
        updates[key] = dict(
            mode="in_place" if same else "replaced",
            content_changed=a["sha256"] != b["sha256"],
            before_bytes=prod(a["shape"]) * 4,
            after_bytes=prod(b["shape"]) * 4,
        )
    summary = dict(
        wall_ns=wall_ns,
        exclusive_ns=elapsed,
        calls=calls,
        before_bytes=sum(x["before_bytes"] for x in updates.values()),
        after_bytes=sum(x["after_bytes"] for x in updates.values()),
        in_place_slots=in_place,
        replaced_slots=replaced,
        includes_compute=True,
    )
    record = dict(
        schema="switch-onset-cache/v1",
        batch=batch,
        patched=patched,
        before=before,
        after=after,
        wall_ns=wall_ns,
        events=events,
        updates=updates,
        summary=summary,
        performance_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )
    return dict(record, record_sha256=digest(record))


def validate(report, batch, patched):
    """Rebuild the diagnostic. A checksum is not an independent source attestation."""
    require(
        type(batch) is int
        and batch in (1, 5, 8, 16)
        and type(patched) is bool
        and type(report) is dict,
        "bad onset cache identity",
    )
    expected = _report(
        batch,
        patched,
        report.get("before"),
        report.get("after"),
        report.get("wall_ns"),
        report.get("events"),
    )
    require(digest(report) == digest(expected), "changed cache report")
    return expected["summary"]


def profile(model, token, cache):
    """Advance the private cache passed by the caller, outside any timing run."""
    import torch
    from transformers.models.qwen3_next import modeling_qwen3_next as hf

    require(
        type(token) is torch.Tensor
        and token.dtype == torch.long
        and token.device.type == "cpu"
        and token.ndim == 2
        and token.shape[1] == 1
        and torch.__version__ == "2.8.0+cpu"
        and torch.get_num_threads() == 1
        and type(model) is hf.Qwen3NextForCausalLM
        and not model.training
        and not torch.is_autocast_enabled("cpu")
        and all(
            p.device.type == "cpu" and p.dtype == torch.float32
            for p in (*model.parameters(), *model.buffers())
        ),
        "expected one token and the pinned single-thread FP32 CPU model",
    )
    batch = token.shape[0]
    patched = "forward" in vars(model)
    before = fingerprint(cache)
    _layout(before, batch, 16)
    source = _slots(cache)
    prior = {key: _storage(x) for key, x in source.items()}
    trace = _Reads(model, hf, patched, cache, source)
    with torch.inference_mode():
        result, wall, events = trace.run(model, token.contiguous(), cache)
    require(
        result.past_key_values is cache
        and list(result.logits.shape) == [batch, 1, 128]
        and result.logits.dtype == torch.float32
        and result.logits.device.type == "cpu"
        and torch.isfinite(result.logits).all().item(),
        "incomplete first-token output",
    )
    target = _slots(cache)
    for key, x in target.items():
        if key.endswith(".conv"):
            require(x is source[key] and _storage(x) == prior[key], "expected in-place convolution")
        else:
            require(
                x is trace.outputs.get(key) and _storage(x) not in prior.values(),
                "wrong replacement",
            )
            if key.startswith("1."):
                require(torch.equal(x[:, :, :16, :], source[key]), "lost KV history")
    report = _report(batch, patched, before, fingerprint(cache), wall, events)
    return report, result.logits

"""Opt-in state observation on one isolated, synchronous, eager decoder. No import hooks."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import secrets

_ATTR = "_mst_switch_state_trace_v1"


def code_pin():
    path = Path(__file__)
    data = path.read_bytes() if path.is_file() else __loader__.get_data(__file__)
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _host(tensor, device):
    import torch

    _check(
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.layout == torch.strided
        and tensor.numel() > 0,
        "need dense, local tensor",
    )
    return tensor.detach().to("cpu").contiguous()


def _fingerprint(value):
    import torch

    dtype = {torch.float32: "FP32", torch.float16: "FP16", torch.bfloat16: "BF16"}.get(value.dtype)
    _check(dtype and torch.isfinite(value).all().item(), "nonfinite or unsupported trace tensor")
    raw = memoryview(value.reshape(-1).view(torch.uint8).numpy())
    return dict(shape=list(value.shape), dtype=dtype, sha256=hashlib.sha256(raw).hexdigest())


def _mapping(values):
    return type(values) in (tuple, list) and all(type(i) is int and i >= 0 for i in values)


def _logical(row, kind, seq, device, occupied, *, gather=None, index=None):
    """Select active physical slices only. No raw padding, free blocks or other request slots."""
    import torch

    base = {"request_id", "layer", "length"}
    full = kind == "full_attention"
    roles = ("key", "value") if full else ("conv", "recurrent")
    extra = {"block_ids", "slot_mapping"} if full else {"slot", "state_index"}
    _check(set(row) == base.union(roles, extra), "incomplete or ambiguous physical cache")
    first, second = (row[k] for k in roles)
    for tensor in (first, second):
        _check(
            isinstance(tensor, torch.Tensor)
            and tensor.device == device
            and tensor.layout == torch.strided
            and tensor.numel() > 0,
            "unsupported cache storage",
        )
        # A cache arena may interleave recurrent and convolution slots with padding.
        # Permit dense transposed rows but never overlapping strides or aliased live slices.
        width = 1
        for stride, size in sorted(zip(tensor.stride()[1:], tensor.shape[1:])):
            if size > 1:
                _check(stride == width, "overlapping or gapped cache axes")
                width *= size
        _check(tensor.stride(0) >= width, "overlapping physical cache rows")

    def claim(value, block):
        start = value[block].data_ptr()
        end = start + value.element_size() * value[block].numel()
        _check(
            start > 0 and all(end <= a or start >= b for a, b in occupied), "aliased cache storage"
        )
        occupied.append((start, end))

    if full:
        _check(
            first.ndim == 4 and first.shape == second.shape and first.dtype == second.dtype,
            "expected matching block, token, head, dim K/V",
        )
        count, size = first.shape[:2]
        pages, slots = row["block_ids"], row["slot_mapping"]
        _check(
            _mapping(pages)
            and len(pages) == (seq + size - 1) // size
            and len(set(pages)) == len(pages)
            and max(pages) < count
            and _mapping(slots)
            and list(slots) == [pages[i // size] * size + i % size for i in range(seq)],
            "inconsistent block table or token slots",
        )

        def select(value):
            for page in pages:
                claim(value, page)
            parts = [
                _host(value[p, : min(size, seq - j * size)], device) for j, p in enumerate(pages)
            ]
            return torch.cat(parts, dim=0).transpose(0, 1).unsqueeze(0).contiguous()

        mapping = tuple(slots)
    else:
        slot = row["slot"]
        _check(
            first.ndim == 3
            and second.ndim == 4
            and first.shape[0] == second.shape[0]
            and type(slot) is int
            and 0 <= slot < first.shape[0]
            and type(row["state_index"]) is int
            and slot == row["state_index"],
            "inconsistent recurrent state slot",
        )

        def select(value):
            claim(value, slot)
            return _host(value[slot : slot + 1], device)

        mapping = (slot,)
    data = {k: select(row[k]) for k in roles}
    if gather is not None:
        data = gather(data, kind=kind, index=index, length=seq)
    return {k: _fingerprint(data[k]) for k in roles}, mapping


class Observer:
    """One prompt, one actual model forward per step. No service credentials are produced here."""

    def __init__(
        self, model, modules, reader, *, spec, prompt_ids, request_id, device, gather=None
    ):
        import torch

        self.device = torch.device(device)
        self.model = model
        self.layers = list(modules)
        self.reader = reader
        self.gather = gather
        self.spec = deepcopy(spec)
        self.request_id = request_id
        self.expected = list(prompt_ids)
        _check(
            (
                self.device == torch.device("cpu")
                or (self.device.type == "npu" and type(self.device.index) is int)
            )
            and type(request_id) is str
            and request_id
            and callable(reader)
            and isinstance(model, torch.nn.Module)
            and callable(getattr(model, "compute_logits", None))
            and model not in self.layers
            and bool(self.layers)
            and len(self.layers) == len(set(self.layers)) == len(spec["layer_types"])
            and set(self.layers) <= set(model.modules())
            and all(k in ("linear_attention", "full_attention") for k in spec["layer_types"])
            and 1 <= len(self.expected) == spec["prompt_tokens"] <= 512
            and type(spec["decode_steps"]) is int
            and 1 <= spec["decode_steps"] <= 16
            and all(type(i) is int and 0 <= i < spec["vocab_size"] for i in self.expected)
            and _digest(self.expected) == spec["input_sha256"],
            "unsupported decoder, device or probe",
        )
        self.run_id = secrets.token_hex(32)
        self.steps = []
        self.maps = {}
        self.handles = []
        self.stage = "new"

    def _registries(self):
        return [
            (tuple(m._forward_pre_hooks), tuple(m._forward_hooks))
            for m in [self.model, *self.layers]
        ]

    def install(self):
        model = self.model
        _check(
            self.stage == "new"
            and not hasattr(model, _ATTR)
            and all(not m.training for m in model.modules())
            and "compute_logits" not in vars(model),
            "trace requires a fresh eval decoder and original logits method",
        )
        self.original = model.compute_logits
        self.registries = self._registries()
        self.pin = code_pin()
        self.wrapper = self._logits
        setattr(model, _ATTR, self)
        self.stage = "installing"
        try:
            self.handles.append(model.register_forward_pre_hook(self._before, with_kwargs=True))
            for i, layer in enumerate(self.layers):
                self.handles.append(layer.register_forward_hook(self._hook(i)))
            self.handles.append(model.register_forward_hook(self._after))
            model.compute_logits = self.wrapper
            self.stage = "ready"
        except BaseException:
            self.release()
            raise
        return self

    def _cache(self, length):
        occupied, rows = [], []
        for i, kind in enumerate(self.spec["layer_types"]):
            row = self.reader(self.request_id, i, kind, length)
            _check(
                type(row) is dict
                and row["request_id"] == self.request_id
                and type(row["layer"]) is int
                and row["layer"] == i
                and type(row["length"]) is int
                and row["length"] == length,
                "cache request, layer or logical length drift",
            )
            state, mapping = _logical(
                row, kind, length, self.device, occupied, gather=self.gather, index=i
            )
            old = self.maps.get(i, ())
            _check(mapping[: len(old)] == old, "cache ownership or block mapping changed")
            self.maps[i] = mapping
            rows.append(state)
        return rows

    def _before(self, model, args, kwargs):
        import torch

        ready = self.stage == "ready"
        self.stage = "failed"
        _check(
            ready
            and len(self.steps) <= self.spec["decode_steps"]
            and not torch.is_grad_enabled()
            and not model.training
            and getattr(model, _ATTR, None) is self
            and model.compute_logits is self.wrapper
            and kwargs.get("inputs_embeds") is None
            and kwargs.get("intermediate_tensors") is None
            and len(args) <= 2
            and not (args and "input_ids" in kwargs)
            and not (len(args) > 1 and "positions" in kwargs),
            "unexpected, nested, training or padded forward",
        )
        tokens = _host(args[0] if args else kwargs.get("input_ids"), self.device)
        positions = _host(args[1] if len(args) > 1 else kwargs.get("positions"), self.device)
        width = len(self.expected)
        self.length = self.spec["prompt_tokens"] + len(self.steps)
        logical = list(range(self.length - width, self.length))
        _check(
            tokens.dtype in (torch.int32, torch.int64)
            and tuple(tokens.shape) in ((width,), (1, width))
            and tokens.reshape(-1).tolist() == self.expected
            and positions.dtype in (torch.int32, torch.int64)
            and tuple(positions.shape) in ((width,), (1, width), (3, width))
            and all(p == logical for p in positions.reshape(-1, width).tolist()),
            "unexpected input IDs or logical positions",
        )
        self.before = None
        if self.steps:
            self.before = _digest(self._cache(self.length - 1))
            _check(self.before == self.after, "cache changed between steps")
        self.hidden = []
        self.stage = "forward"

    def _hook(self, index):
        def observe(module, args, output):
            ready = self.stage == "forward"
            self.stage = "failed"
            _check(ready and len(self.hidden) == index, "duplicate or reordered decoder layer")
            if type(output) is tuple:
                _check(len(output) == 2, "unknown split residual")
                h, residual = output
                value = _host(h, self.device)
                if residual is not None:
                    r = _host(residual, self.device)
                    _check(
                        value.shape == r.shape and value.dtype == r.dtype, "invalid residual shape"
                    )
                    value = value + r
            else:
                value = _host(output, self.device)
            if value.ndim == 2:
                value = value.unsqueeze(0)
            _check(
                value.ndim == 3 and tuple(value.shape[:2]) == (1, len(self.expected)),
                "padded, sharded or multi-request hidden states",
            )
            self.hidden.append(_fingerprint(value))
            self.stage = "forward"

        return observe

    def _after(self, model, args, output):
        ready = self.stage == "forward"
        self.stage = "failed"
        _check(ready and len(self.hidden) == len(self.layers), "missing decoder forward")
        self.projected = self._last(output, len(self.expected))
        self.rows = self._cache(self.length)
        self.after = _digest(self.rows)
        for row, hidden in zip(self.rows, self.hidden):
            row["hidden"] = hidden
        self.stage = "logits"

    def _last(self, value, width):
        import torch

        _check(isinstance(value, torch.Tensor), "missing final hidden state")
        if value.ndim == 3 and value.shape[0] == 1:
            value = value[0]
        _check(
            value.ndim == 2
            and value.shape[0] == width
            and value.shape[1] == self.hidden[-1]["shape"][-1],
            "unknown final hidden state shape",
        )
        return _fingerprint(_host(value[-1:], self.device))

    def _logits(self, *args, **kwargs):
        ready = self.stage == "logits"
        self.stage = "failed"
        _check(ready, "unexpected logits projection")
        hidden = args[0] if args else kwargs.get("hidden_states")
        _check(
            self._last(hidden, 1) == self.projected,
            "logits do not correspond to the final forward token",
        )
        output = self.original(*args, **kwargs)
        scores = _host(output, self.device)
        _check(
            tuple(scores.shape) == (1, self.spec["vocab_size"]),
            "need one full vocabulary projection",
        )
        self.scores = _fingerprint(scores)
        self.greedy = int(scores.argmax(-1).item())
        self.stage = "sample"
        return output

    def sample(self, token_id):
        ready = self.stage == "sample"
        self.stage = "failed"
        _check(
            ready and type(token_id) is int and token_id == self.greedy,
            "sample missing or different from greedy logits",
        )
        self.steps.append(
            dict(
                input_sha256=_digest(self.expected),
                cache_before_sha256=self.before,
                token_sha256=_digest([token_id]),
                logits=self.scores,
                layers=self.rows,
            )
        )
        self.expected = [token_id]
        self.stage = "ready"

    def release(self):
        """Remove only owned hooks and restore the original bound method even after a failed step."""
        model = self.model
        _check(self.stage not in ("new", "closed"), "no installed state probe")
        complete = self.stage == "ready" and len(self.steps) == 1 + self.spec["decode_steps"]
        self.stage = "closed"
        dirty = getattr(model, _ATTR, None) is not self
        for handle in reversed(self.handles):
            try:
                handle.remove()
            except Exception:
                dirty = True
        if vars(model).get("compute_logits") is self.wrapper:
            del model.compute_logits
        else:
            dirty = True
        if getattr(model, _ATTR, None) is self:
            delattr(model, _ATTR)
        _check(
            not dirty
            and model.compute_logits == self.original
            and self._registries() == self.registries
            and code_pin() == self.pin,
            "state probe restoration failed",
        )
        return dict(
            run_id=self.run_id,
            steps=deepcopy(self.steps),
            complete=complete,
            released=True,
            device=str(self.device),
            worker_sha256=self.pin,
            mapping_sha256=_digest(self.maps),
            request_sha256=_digest(self.request_id),
            scope="offline" if self.device.type == "cpu" else "device_capture",
        )

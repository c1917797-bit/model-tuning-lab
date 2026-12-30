"""Exclusive call intervals for the tiny CPU continuation diagnostic.

Only the selected GDN projections, backend calls and explicit patch checks
are timed. History copy covers copy(cache) and the convolution slot clone,
not list assignments. Validation covers _tensor including finite checks.
The remainder includes other layers, dispatch, scheduling and instrumentation.
Never use these instrumented timings as benchmark samples.
"""

from copy import copy
import sys
from time import perf_counter_ns

from switch_qwen_cpu import _paths
from switch_trial import digest, require


PHASES = ("initial", "continuation", "decode")
LAYERS = (0, 2)
GROUP = {
    "copy_cache": "history_copy",
    "clone_conv": "history_copy",
    "in_proj_qkvz": "projection",
    "in_proj_ba": "projection",
    "out_proj": "projection",
    "chunk": "recurrence",
    "seeded_chunk": "recurrence",
    "recurrent": "recurrence",
    "conv1d": "convolution",
    "causal_conv1d_update": "convolution",
    "check_tensor": "validation",
}


def _inputs(batch, cuts, patched):
    require(
        type(batch) is int
        and batch in (1, 5, 8, 16)
        and type(cuts) is list
        and all(type(n) is int and n > 0 for n in cuts)
        and sum(cuts) == 17
        and type(patched) is bool,
        "expected the complete 17-token CPU diagnostic",
    )


def _phase(index, width):
    return "initial" if not index else "decode" if width == 1 else "continuation"


def _expected(phase, patched):
    seeded = patched and phase == "continuation"
    if seeded:
        yield "copy_cache", None
    for layer in LAYERS:
        if seeded:
            for _ in range(5):  # Hidden tensor and both slots on each GDN layer.
                yield "check_tensor", layer
            yield "clone_conv", layer
            yield "copy_cache", layer
        yield "in_proj_qkvz", layer
        yield "in_proj_ba", layer
        yield ("causal_conv1d_update" if seeded or phase == "decode" else "conv1d"), layer
        yield ("recurrent" if phase == "decode" else "seeded_chunk" if seeded else "chunk"), layer
        yield "out_proj", layer
        if seeded:
            for _ in range(3):  # Output, convolution state and recurrent state.
                yield "check_tensor", layer


def _totals(steps):
    wall = 0
    calls = dict.fromkeys(GROUP, 0)
    elapsed = dict.fromkeys(GROUP.values(), 0)
    for step in steps:
        wall += step["wall_ns"]
        for event in step["events"]:
            key = event["name"]
            calls[key] += 1
            elapsed[GROUP[key]] += event["end_ns"] - event["start_ns"]
    elapsed["other"] = wall - sum(elapsed.values())
    return dict(wall_ns=wall, exclusive_ns=elapsed, calls=calls)


def _report(batch, cuts, patched, steps):
    summary = _totals(steps)
    summary["phases"] = {p: _totals(s for s in steps if s["phase"] == p) for p in PHASES}
    # This is a separate slice of the same observations, never a fourth additive phase.
    summary["last"] = _totals(steps[-1:])
    return dict(
        schema="switch-prefill-costs/v1",
        batch=batch,
        cuts=cuts.copy(),
        patched=patched,
        steps=steps,
        summary=summary,
        performance_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )


def validate(report, batch, cuts, patched):
    """Reconstruct counts and partitions from ordered events without loading torch."""
    _inputs(batch, cuts, patched)
    steps = report.get("steps") if type(report) is dict else None
    require(type(steps) is list and len(steps) == len(cuts), "missing prefill profile steps")
    prefix = 0
    for i, (step, width) in enumerate(zip(steps, cuts)):
        phase = _phase(i, width)
        prefix += width
        require(
            type(step) is dict
            and step.keys() == {"phase", "prefix", "width", "wall_ns", "events", "is_last"}
            and step["phase"] == phase
            and type(step["prefix"]) is int
            and step["prefix"] == prefix
            and type(step["width"]) is int
            and step["width"] == width
            and step["is_last"] is (i == len(steps) - 1)
            and type(step["wall_ns"]) is int
            and 0 < step["wall_ns"] < 2**63,
            "wrong profile step, phase or span",
        )
        events = step["events"]
        expected = list(_expected(phase, patched))
        require(type(events) is list and len(events) == len(expected), "incomplete GDN events")
        prev = 0
        for e, (key, layer) in zip(events, expected):
            require(
                type(e) is dict
                and e.keys() == {"name", "layer", "start_ns", "end_ns"}
                and e["name"] == key
                and type(e["layer"]) is type(layer)
                and e["layer"] == layer
                and type(e["start_ns"]) is type(e["end_ns"]) is int
                and prev <= e["start_ns"] < e["end_ns"] <= step["wall_ns"],
                "unknown, missing or overlapping GDN call interval",
            )
            prev = e["end_ns"]
    bound = _report(batch, cuts, patched, steps)
    require(digest(report) == digest(bound), "changed profile identity or summary")
    return bound["summary"]


class _Trace:
    """Recognize loaded functions by code identity, never by a matching name alone."""

    def __init__(self, model, hf, patched):
        import torch

        self.module_sites = {}
        self.codes = {
            id(torch.nn.Linear.forward.__code__): "module",
            id(torch.nn.Conv1d.forward.__code__): "module",
            id(hf.Qwen3NextGatedDeltaNet.forward.__code__): "gdn",
            id(hf.torch_chunk_gated_delta_rule.__code__): "chunk",
            id(hf.torch_recurrent_gated_delta_rule.__code__): "recurrent",
            id(hf.torch_causal_conv1d_update.__code__): "causal_conv1d_update",
        }
        blocks = [model.model.layers[i].linear_attn for i in LAYERS]
        for i, block in zip(LAYERS, blocks):
            for key in ("in_proj_qkvz", "in_proj_ba", "out_proj", "conv1d"):
                self.module_sites[id(getattr(block, key))] = (key, i)
        self.continuation = None
        self.cache_type = hf.Qwen3NextDynamicCache
        if patched:
            runtime = model.forward.__globals__
            require(
                runtime["__name__"] in ("mst_prefill_kernel", "switch_prefill_runtime")
                and all(b.forward.__globals__ is runtime for b in blocks),
                "unknown prefill intervention",
            )
            self.continuation = runtime["_continue"].__code__
            self.entry = model.forward.__code__
            self.codes.update(
                {
                    id(self.continuation): "continue",
                    id(runtime["_tensor"].__code__): "check_tensor",
                    id(copy.__code__): "copy_cache",
                }
            )
        else:
            require(all("forward" not in vars(b) for b in blocks), "unexpected patched GDN block")

    def run(self, model, ids, cache):
        self.pending = self.layer = None
        self.events = []
        require(sys.getprofile() is None, "CPU profiler already in use")
        try:
            sys.setprofile(self)
            self.origin = perf_counter_ns()
            result = _paths(model, ids, cache)
            elapsed = perf_counter_ns() - self.origin
            require(sys.getprofile() is self and self.pending is None, "incomplete CPU trace")
        finally:
            sys.setprofile(None)
        return result, elapsed, self.events

    def __call__(self, frame, event, arg):
        if self.pending is not None:
            # A selected interval includes its children. The frozen call sequence
            # below rejects missing siblings instead of counting nested time twice.
            if frame is self.pending and event == self.stop_event:
                end = perf_counter_ns() - self.origin
                self.events.append(
                    dict(name=self.key, layer=self.owner, start_ns=self.start, end_ns=end)
                )
                self.pending = None
            return
        code = frame.f_code
        owner = self.layer
        if event == "call":
            key = self.codes.get(id(code))
            if key is None:
                return
            if key in ("gdn", "continue"):
                self.layer = frame.f_locals["self" if key == "gdn" else "block"].layer_idx
                return
            if key == "module":
                site = self.module_sites.get(id(frame.f_locals["self"]))
                if site is None:
                    return
                key, owner = site
            elif key == "copy_cache":
                parent = frame.f_back.f_code
                if type(frame.f_locals["x"]) is not self.cache_type:
                    return
                if parent is self.entry:
                    owner = None
                elif parent is not self.continuation:
                    return
            elif key == "chunk" and frame.f_locals["initial_state"] is not None:
                key = "seeded_chunk"
            self.stop_event = "return"
        elif event == "c_call" and code is self.continuation and arg.__name__ == "clone":
            key = "clone_conv"
            self.stop_event = "c_return"
        else:
            return
        self.pending, self.key, self.owner = frame, key, owner
        self.start = perf_counter_ns() - self.origin


def profile(model, ids, cuts):
    """One fresh-cache, instrumented pass. No timer for slicing, concatenation or setup."""
    import torch
    from transformers.models.qwen3_next import modeling_qwen3_next as hf

    require(
        type(ids) is torch.Tensor
        and ids.device.type == "cpu"
        and ids.dtype == torch.long
        and ids.ndim == 2
        and ids.shape[1] == 17
        and torch.__version__ == "2.8.0+cpu"
        and torch.get_num_threads() == 1
        and type(model) is hf.Qwen3NextForCausalLM
        and not model.training
        and not torch.is_autocast_enabled("cpu")
        and all(
            p.device.type == "cpu" and p.dtype == torch.float32
            for p in (*model.parameters(), *model.buffers())
        ),
        "expected pinned single-thread FP32 CPU model and token ids",
    )
    batch = ids.shape[0]
    patched = "forward" in vars(model)
    _inputs(batch, cuts, patched)
    trace = _Trace(model, hf, patched)
    cache, steps, outputs = None, [], []
    with torch.inference_mode():
        prefix = 0
        for index, width in enumerate(cuts):
            part = ids[:, prefix : prefix + width].contiguous()
            result, elapsed, events = trace.run(model, part, cache)
            prefix += width
            outputs.append(result.logits)
            cache = result.past_key_values
            steps.append(
                dict(
                    phase=_phase(index, width),
                    width=width,
                    prefix=prefix,
                    wall_ns=elapsed,
                    events=events,
                    is_last=prefix == 17,
                )
            )
        logits = torch.cat(outputs, dim=1)
    require(
        list(logits.shape) == [batch, 17, 128]
        and logits.device.type == "cpu"
        and logits.dtype == torch.float32
        and torch.isfinite(logits).all().item(),
        "bad diagnostic logits",
    )
    report = _report(batch, cuts, patched, steps)
    validate(report, batch, cuts, patched)
    return report, logits

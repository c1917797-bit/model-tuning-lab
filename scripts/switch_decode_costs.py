"""Instrument the fixed 16-token prefix and eight forced single-token CPU calls.

A singleton in the prefix may use the recurrent backend. Its time still belongs
to prefill. Instrumentation timings are diagnostics only, never service samples.
"""

from switch_prefill_costs import _Trace, _expected, _phase, _totals
from switch_trial import digest, require


PREFIX = 16
DECODE = 8


def _inputs(batch, cuts, patched):
    require(
        type(batch) is int
        and batch in (1, 5, 8, 16)
        and type(cuts) is list
        and DECODE < len(cuts) <= PREFIX + DECODE
        and all(type(n) is int and n > 0 for n in cuts)
        and sum(cuts[:-DECODE]) == PREFIX
        and cuts[-DECODE:] == [1] * DECODE
        and type(patched) is bool,
        "expected the complete 16 + 8 CPU diagnostic",
    )


def _step(prefix, width, wall_ns, events):
    return dict(
        phase="prefill" if prefix <= PREFIX else "decode",
        prefix=prefix,
        width=width,
        wall_ns=wall_ns,
        events=events,
    )


def _report(batch, cuts, patched, steps):
    return dict(
        schema="switch-decode-costs/v1",
        batch=batch,
        cuts=cuts.copy(),
        patched=patched,
        steps=steps,
        summary=dict(prefill=_totals(steps[:-DECODE]), decode=_totals(steps[-DECODE:])),
        performance_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )


def validate(report, batch, cuts, patched):
    """Check original intervals, identities and both partitions without model imports."""
    _inputs(batch, cuts, patched)
    steps = report.get("steps") if type(report) is dict else None
    require(type(steps) is list and len(steps) == len(cuts), "missing decode profile steps")
    prefix, bound_steps = 0, []
    for index, (step, width) in enumerate(zip(steps, cuts)):
        require(type(step) is dict, "bad decode profile step")
        prefix += width
        span, events = step.get("wall_ns"), step.get("events")
        require(type(span) is int and 0 < span < 2**63, "invalid CPU call span")
        # Backend dispatch follows width and cache presence, not the logical phase.
        expected = list(_expected(_phase(index, width), patched))
        require(type(events) is list and len(events) == len(expected), "incomplete GDN events")
        previous, bound = 0, []
        for event, (name, layer) in zip(events, expected):
            require(type(event) is dict, "bad GDN event")
            start, end = event.get("start_ns"), event.get("end_ns")
            require(
                type(start) is type(end) is int and previous <= start < end <= span,
                "invalid or overlapping GDN call interval",
            )
            previous = end
            bound.append(dict(name=name, layer=layer, start_ns=start, end_ns=end))
        bound_steps.append(_step(prefix, width, span, bound))
    expected_report = _report(batch, cuts, patched, bound_steps)
    require(digest(report) == digest(expected_report), "changed decode events, identity or summary")
    return expected_report["summary"]


def profile(model, ids, cuts):
    """Time one fresh-cache sequence. Exclude input slicing and output assembly."""
    import torch
    from transformers.models.qwen3_next import modeling_qwen3_next as hf

    require(
        type(ids) is torch.Tensor
        and ids.device.type == "cpu"
        and ids.dtype == torch.long
        and ids.ndim == 2
        and ids.shape[1] == PREFIX + DECODE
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
        for width in cuts:
            part = ids[:, prefix : prefix + width].contiguous()
            result, elapsed, events = trace.run(model, part, cache)
            prefix += width
            cache = result.past_key_values
            require(cache.get_seq_length() == prefix, "incomplete CPU cache prefix")
            outputs.append(result.logits)
            steps.append(_step(prefix, width, elapsed, events))
        logits = torch.cat(outputs, dim=1)
    require(
        list(logits.shape) == [batch, PREFIX + DECODE, 128]
        and logits.device.type == "cpu"
        and logits.dtype == torch.float32
        and torch.isfinite(logits).all().item(),
        "bad diagnostic logits",
    )
    report = _report(batch, cuts, patched, steps)
    validate(report, batch, cuts, patched)
    return report, logits

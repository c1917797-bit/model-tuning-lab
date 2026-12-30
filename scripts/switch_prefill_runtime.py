"""Cached multi-token continuation on a source-checked, tiny Qwen3Next CPU model.

The optional package checks the owning model and source before installing
these instance methods. No class, global dispatcher or framework file changes.
"""

from contextlib import contextmanager
from copy import copy
from functools import wraps
import os
from threading import get_ident

import torch


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _tensor(value, shape):
    return (
        type(value) is torch.Tensor
        and value.device.type == "cpu"
        and value.dtype == torch.float32
        and value.layout == torch.strided
        and not value.requires_grad
        and tuple(value.shape) == shape
        and torch.isfinite(value).all().item()
    )


def _continue(block, hidden, cache, positions, mask):
    """Reuse the pinned projection, native depthwise update and chunked rule.

    The native multi-token forward overwrites the convolution slot before
    calling its convolution backend. Use private slots and seed both backends
    from the preceding prefix. Publish neither state until both calls succeed.
    """
    index = block.layer_idx
    batch, width, _ = hidden.shape
    # The intervening full-attention layer has already appended KV at layer 2.
    start = cache.get_seq_length() - (width if index == 2 else 0)
    _check(
        not block.training
        and torch.is_inference_mode_enabled()
        and not torch.is_autocast_enabled("cpu")
        and mask is None
        and batch in (1, 5, 8, 16)
        and 0 < start < start + width <= 128
        and _tensor(hidden, (batch, width, 32))
        and type(positions) is torch.Tensor
        and positions.device.type == "cpu"
        and positions.dtype == torch.long
        and torch.equal(positions, torch.arange(start, start + width, device="cpu")),
        "unsupported cached continuation or noncontiguous positions",
    )
    for layer in (0, 2):
        _check(
            _tensor(cache.conv_states[layer], (batch, 544, 4))
            and _tensor(cache.recurrent_states[layer], (batch, 4, 8, 128)),
            "incomplete linear attention history",
        )
    conv = cache.conv_states[index].clone()
    recurrent = cache.recurrent_states[index]
    local = copy(cache)
    local.conv_states = list(cache.conv_states)
    local.recurrent_states = list(cache.recurrent_states)
    calls = []

    def advance(*, x, weight, bias, activation, seq_idx):
        _check(not calls and seq_idx is None, "unexpected convolution scope")
        calls.append("conv")
        return block.causal_conv1d_update(x, conv, weight, bias, activation)

    def seeded(*args, **kwargs):
        _check(
            calls == ["conv"]
            and kwargs["initial_state"] is None
            and kwargs["output_final_state"] is True,
            "unexpected recurrence scope",
        )
        calls.append("recurrent")
        return block.chunk_gated_delta_rule(*args, **dict(kwargs, initial_state=recurrent))

    # Only the two plain backend attributes differ on this ephemeral receiver.
    # Do not replace submodules or temporarily change the live instance.
    receiver = copy(block)
    vars(receiver).update(causal_conv1d_fn=advance, chunk_gated_delta_rule=seeded)
    output = type(block).forward(receiver, hidden, local, positions, mask)
    last = local.recurrent_states[index]
    _check(
        calls == ["conv", "recurrent"]
        and _tensor(output, (batch, width, 32))
        and _tensor(conv, (batch, 544, 4))
        and _tensor(last, (batch, 4, 8, 128)),
        "incomplete or nonfinite continuation",
    )
    cache.conv_states[index] = conv
    cache.recurrent_states[index] = last
    return output


def _entry(model, check_worker):
    """Check inputs before the framework discards the original attention mask."""
    original = model.forward

    @wraps(original)
    def checked(*args, **kwargs):
        check_worker()
        _check(
            not args
            and kwargs.keys() <= {"input_ids", "past_key_values", "use_cache"}
            and kwargs.get("use_cache") is True
            and torch.is_inference_mode_enabled()
            and not torch.is_autocast_enabled("cpu")
            and not model.training,
            "expected unmasked CPU inference with explicit cache",
        )
        ids = kwargs.get("input_ids")
        _check(
            type(ids) is torch.Tensor
            and ids.device.type == "cpu"
            and ids.dtype == torch.long
            and ids.ndim == 2
            and ids.shape[0] in (1, 5, 8, 16)
            and 0 < ids.shape[1] <= 128,
            "unsupported prefill inputs",
        )
        cache = kwargs.get("past_key_values")
        if cache is None:
            return original(**kwargs)
        from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextDynamicCache

        _check(
            type(cache) is Qwen3NextDynamicCache
            and cache.has_previous_state
            and 0 < cache.get_seq_length() <= 128 - ids.shape[1],
            "unsupported cached prefix",
        )
        if ids.shape[1] == 1:
            return original(**kwargs)
        # Multi-token updates replace slots (KV uses cat), so private lists
        # prevent partial writes if a later decoder layer or a marker fails.
        pending = copy(cache)
        fields = ("conv_states", "recurrent_states", "key_cache", "value_cache")
        for field in fields:
            setattr(pending, field, list(getattr(cache, field)))
        result = original(**dict(kwargs, past_key_values=pending))
        _check(result.past_key_values is pending, "unexpected continuation cache")
        result.past_key_values = cache
        for field in fields:
            getattr(cache, field)[:] = getattr(pending, field)
        return result

    return checked


@contextmanager
def installed(targets, mark, *, model):
    """Only the loader enters this scope. Disabled workers use the native path."""
    worker = (os.getpid(), get_ident())
    targets = tuple(targets)
    changed = []
    active = False

    def check_worker():
        _check(
            active and worker == (os.getpid(), get_ident()) and torch.get_num_threads() == 1,
            "inactive or foreign prefill worker",
        )

    def wrap(block):
        original = block.forward

        @wraps(original)
        def bound(hidden_states, cache_params=None, cache_position=None, attention_mask=None):
            check_worker()
            _check(vars(block).get("forward") is bound, "lost prefill instance")
            if cache_params is None or hidden_states.shape[1] == 1:
                mark("fallback")
                return original(hidden_states, cache_params, cache_position, attention_mask)
            if not cache_params.has_previous_state:
                _check(
                    cache_params.conv_states[block.layer_idx] is None
                    and cache_params.recurrent_states[block.layer_idx] is None
                    and (cache_position is None or cache_position[0].item() == 0),
                    "missing continuation history",
                )
                mark("fallback")
                return original(hidden_states, cache_params, cache_position, attention_mask)
            result = _continue(block, hidden_states, cache_params, cache_position, attention_mask)
            mark("hit")
            return result

        return bound

    _check(
        [block.layer_idx for block in targets] == [0, 2]
        and all("forward" not in vars(block) for block in targets),
        "unexpected prefill targets",
    )
    try:
        _check(
            "forward" not in vars(model)
            and all(model.model.layers[b.layer_idx].linear_attn is b for b in targets),
            "unexpected model owner",
        )
        entry = _entry(model, check_worker)
        model.forward = entry
        changed.append((model, entry))
        for block in targets:
            bound = wrap(block)
            block.forward = bound
            changed.append((block, bound))
        active = True
        yield
    finally:
        active = False
        owned = all(vars(block).get("forward") is bound for block, bound in changed)
        for block, bound in reversed(changed):
            if vars(block).get("forward") is bound:
                del block.forward
        _check(owned, "prefill patch ownership changed")

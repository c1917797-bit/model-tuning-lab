"""Single-column FP32 decode kernel for the pinned native Qwen3Next CPU fallback.

The trusted loader owns source authentication, opt-in and removal. Importing
this file installs nothing. No caller buffer is used as scratch space.
"""

import math

import torch
import torch.nn.functional as F


def _accepts(x, cache, weight, bias, activation):
    if (
        bias is not None
        or (activation is not None and (type(activation) is not str or activation != "silu"))
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cpu")
        or not torch.backends.mkldnn.enabled
    ):
        return False
    for t in (x, cache, weight):
        if (
            type(t) is not torch.Tensor
            or t.device.type != "cpu"
            or t.dtype != torch.float32
            or t.layout != torch.strided
            or t.is_neg()
            or t.has_names()
        ):
            return False
    # A squeezed model parameter can retain requires_grad even in inference
    # mode. It is read only. Cache and token activations must not require it.
    if (
        x.requires_grad
        or cache.requires_grad
        or (cache.is_inference() and not torch.is_inference_mode_enabled())
        or x.shape != (1, 544, 1)
        or cache.shape != (1, 544, 4)
        or weight.shape != (544, 4)
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or cache.stride()[1:] not in ((4, 1), (1, 544))
    ):
        return False
    # All three accepted views are dense, including a transposed history.
    # Check physical byte ranges even for independently wrapped shared memory.
    spans = sorted((t.data_ptr(), t.numel() * 4) for t in (x, cache, weight))
    if any(start + n > nxt for (start, n), (nxt, _) in zip(spans, spans[1:])):
        return False
    return all(math.isfinite(extreme) for t in (x, cache, weight) for extreme in torch.aminmax(t))


def make(original, mark):
    """Return one local wrapper, never patch a class or global dispatcher."""
    supported = torch.__version__ == "2.8.0+cpu"

    def update(hidden_states, conv_state, weight, bias=None, activation=None):
        if not supported or not _accepts(hidden_states, conv_state, weight, bias, activation):
            mark("fallback")
            return original(hidden_states, conv_state, weight, bias, activation)

        # Only the last four columns contribute to the consumed result. Cat
        # materializes private storage before the single native cache write.
        window = torch.cat((conv_state.narrow(2, 1, 3), hidden_states), dim=-1)
        conv_state.copy_(window)
        last = F.conv1d(window, weight.unsqueeze(1), groups=544)
        # Native SiLU sees the odd elements of a two-column result. A contiguous
        # input takes a different rounding path on this CPU. Reuse the now-dead
        # window for the exact strided view, writing every element before use.
        sliced = window.as_strided((1, 544, 1), (1088, 2, 1), 1)
        sliced.copy_(last)
        output = F.silu(sliced)
        mark("hit")
        return output

    return update

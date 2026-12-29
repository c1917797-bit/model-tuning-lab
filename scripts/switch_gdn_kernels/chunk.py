"""Private, CPU-only short Prefill adapter for the reviewed Qwen3Next torch fallback."""

import functools
import hashlib
import inspect
from pathlib import Path
import sys
from types import FunctionType

MODULE = "transformers.models.qwen3_next.modeling_qwen3_next"
SOURCE = "ce8dd330895e7b589a773e3aa1574f3f6b1749ad052d0b55efc94a0dc8502dd4"
SYMBOL = "torch_chunk_gated_delta_rule"
CHUNK = 64


def _reviewed(original):
    module = sys.modules.get(MODULE)
    if (
        module is None
        or type(original) is not FunctionType
        or getattr(module, SYMBOL, None) is not original
    ):
        return None
    try:
        import torch
        import transformers

        source = Path(module.__file__).resolve(strict=True)
        norm = module.l2norm
        if (
            transformers.__version__ != "4.57.6"
            or torch.__version__ != "2.8.0+cpu"
            or hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE
            or module.torch is not torch
            or module.F is not torch.nn.functional
            or "range" in vars(module)
            or original.__defaults__ != (CHUNK, None, False, False)
        ):
            return None
        for fn, name, line in ((original, SYMBOL, 442), (norm, "l2norm", 436)):
            if (
                type(fn) is not FunctionType
                or fn.__globals__ is not vars(module)
                or fn.__module__ != MODULE
                or fn.__qualname__ != name
                or fn.__code__.co_name != name
                or fn.__code__.co_firstlineno != line
                or Path(fn.__code__.co_filename).resolve(strict=True) != source
                or fn.__closure__ is not None
            ):
                return None
        return module, torch, norm
    except (AttributeError, ImportError, OSError, TypeError, ValueError, RuntimeError):
        return None


def _eligible(torch, args):
    if (
        torch.is_grad_enabled()
        or torch.is_autocast_enabled("cpu")
        or torch.get_float32_matmul_precision() != "highest"
        or torch.jit.is_tracing()
        or torch.compiler.is_compiling()
        or torch._C._len_torch_dispatch_stack()
        or type(args["chunk_size"]) is not int
        or args["chunk_size"] != CHUNK
        or args["initial_state"] is not None
        or args["output_final_state"] is not True
        or args["use_qk_l2norm_in_kernel"] is not True
    ):
        return False
    tensors = tuple(args[k] for k in ("query", "key", "value", "g", "beta"))
    if any(type(x) is not torch.Tensor for x in tensors) or torch.overrides.has_torch_function(
        tensors
    ):
        return False
    if any(
        x.device.type != "cpu"
        or x.dtype != torch.float32
        or x.layout != torch.strided
        or x.requires_grad
        or x.has_names()
        or x.is_neg()
        or x.is_conj()
        or x.is_nested
        for x in tensors
    ):
        return False
    q, k, v, g, beta = tensors
    if q.ndim != 4 or not 2 <= q.shape[1] < CHUNK:
        return False
    n = q.shape[1]
    if not (
        q.shape == k.shape == (1, n, 4, 8)
        and v.shape == (1, n, 4, 128)
        and g.shape == beta.shape == (1, n, 4)
        and all(x.is_contiguous() for x in (q, k, g, beta))
        # Value is a slice of the real convolution, with sequence as the fast axis.
        and (v.is_contiguous() or v.stride() == (n, 1, 128 * n, n))
    ):
        return False
    # Keep every real recurrence finite. A padded zero times NaN/Inf would not be zero.
    for x, bounds in zip(tensors, ((-64, 64), (-64, 64), (-64, 64), (-256, 0), (0, 1))):
        lower, upper = torch.aminmax(x)
        if not (bounds[0] <= lower.item() and upper.item() <= bounds[1]):
            return False
    return True


def _rows(n, start, stop):
    # The other range in this revision is (0, number_of_chunks). Always preserve it.
    return range(start, n if (start, stop) == (1, CHUNK) else stop)


def make(original, mark):
    """Return a callable only. The caller owns instance binding, activation and removal."""
    reviewed = _reviewed(original)
    if reviewed:
        module, torch, norm = reviewed
        signature = inspect.signature(original)
        code = original.__code__
        defaults = original.__defaults__
        norm_code = norm.__code__

    @functools.wraps(original)
    def call(*args, **kwargs):
        if (
            reviewed
            and getattr(module, SYMBOL, None) is original
            and original.__code__ is code
            and original.__defaults__ is defaults
            and getattr(module, "l2norm", None) is norm
            and norm.__code__ is norm_code
            and getattr(module, "torch", None) is torch
            and getattr(module, "F", None) is torch.nn.functional
            and "range" not in vars(module)
        ):
            try:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                eligible = _eligible(torch, bound.arguments)
            except (TypeError, ValueError, AttributeError, RuntimeError, KeyError):
                eligible = False
            if eligible:
                # Reuse the loaded code object with a fresh, per-call namespace.
                # No edits to builtins, the framework module or any shared function.
                private = {
                    "__builtins__": {},
                    "torch": torch,
                    "F": torch.nn.functional,
                    "l2norm": norm,
                    "range": functools.partial(_rows, bound.arguments["query"].shape[1]),
                }
                result = FunctionType(code, private, SYMBOL, defaults)(*args, **kwargs)
                mark("hit")
                return result
        mark("fallback")
        return original(*args, **kwargs)

    return call

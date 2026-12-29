"""CPU norm method boundary, shared by instance checks and the source archive."""

import functools
import hashlib
import inspect
import os
from pathlib import Path
import sys


def original_class(module_name, owner_name, sha):
    module = sys.modules.get(module_name)
    if module is None:
        raise ValueError("load the reviewed CPU model before applying the local norm")
    owner = vars(module)[owner_name]
    method = vars(owner)["forward"]
    path = Path(module.__file__).resolve()
    if (
        owner.__module__ != module_name
        or method.__module__ != module_name
        or method.__qualname__ != owner_name + ".forward"
        or method.__code__.co_firstlineno != 74
        or Path(inspect.getsourcefile(method)).resolve() != path
        or hashlib.sha256(path.read_bytes()).hexdigest() != sha
        or "torch" not in vars(module)
    ):
        raise ValueError("unapproved RMSNormGated method or revision")
    return owner, method


def replacement(original, handles, stats, hits, mark):
    import torch

    pid = os.getpid()

    @functools.wraps(original)
    def run(self, hidden_states, gate=None):
        def fallback():
            stats["fallback"] += 1
            mark("MST_GATE_FALLBACK")
            return original(self, hidden_states, gate)

        if os.getpid() != pid:
            raise RuntimeError("activate in a fresh worker")
        if (
            self.training
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cpu")
            or type(hidden_states) is not torch.Tensor
            or type(gate) is not torch.Tensor
            or type(self.weight) is not torch.nn.Parameter
            or self.variance_epsilon != 1e-6
        ):
            return fallback()
        shape = tuple(hidden_states.shape)
        handle = handles.get((shape, str(hidden_states.dtype)))
        args = (hidden_states, gate, self.weight.detach())
        if handle is None or not handle.accepts(*args):
            return fallback()
        output = handle.op(*args)
        stats["cpu"] += 1
        hits["x".join(map(str, shape))] += 1
        mark("MST_GATE_HOT")
        return output

    return run

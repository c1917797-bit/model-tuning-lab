"""Bind the reviewed split implementation to the Qwen receiver used by the custom op."""
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys


LAYERS = tuple(i for i in range(64) if i % 4 != 3)
PINS = {
    "gdn_split_probe.py": "9332ea42fd760c2a17e83eb22975ff70fbd95e6e48b0f48c99f4c632ea0c75a1",
    "patch_qwen3_5.py": "d03acb92eb9f42070bb3097d4ec5536fdaa12e8fb7ab19932b83bda12bd45737",
    "qwen_gdn_linear_attn.py": "b80f8e6f3fff442fb880aebb3209c52f814f66490009f4ac4003de603576d10a",
    "forward_context.py": "cc1473477dcc7b762c3901b25cc7bf35c06a2c42f193136fed553abf6fe33f0e",
}


def need(ok, reason):
    if not ok:
        raise RuntimeError("GDN split binding: " + reason)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def inventory(table, donor, receiver, expected):
    need(donor is not receiver and donor._forward_core is receiver._forward_core is expected
         and donor.forward is receiver.forward, "Qwen/Ascend alias changed")
    receivers = {}
    for key, obj in table.items():
        if not isinstance(obj, receiver):
            continue
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
        need(match and type(obj) is receiver and key == obj.prefix, "unverified receiver")
        index = int(match.group(1))
        need(index not in receivers and "_forward_core" not in vars(obj)
             and obj._forward_core.__func__ is expected and obj.forward.__func__ is donor.forward,
             "duplicate layer or method override")
        receivers[index] = obj
    need(sorted(receivers) == list(LAYERS), "expected all 48 Qwen GDN receivers")
    return receivers


def bind(runner, table, donor, receiver, get_context, install_probe, emit):
    native = donor._forward_core
    prior = inventory(table, donor, receiver, native)
    # The legacy hook implements all row transformations, reference checks,
    # builder metadata and per-rank counters. It changes only the donor class.
    install_probe()
    patched = donor._forward_core
    need(patched is not native and receiver._forward_core is native,
         "unexpected receiver or missing donor hook")
    run = runner.execute_model
    by_prefix = {obj.prefix: i for i,obj in prior.items()}
    active = None
    warmed = False
    mixed_number = 0

    @wraps(patched)
    def checked(self, *args, **kwargs):
        if active is not None:
            i = by_prefix.get(self.prefix)
            ctx = get_context()
            need(i is not None and prior[i] is self and ctx.no_compile_layers[self.prefix] is self
                 and i not in active["layers"], "unbound or repeated GDN receiver")
            if active["event"] == "mixed":
                meta = ctx.attn_metadata[self.prefix]
                info = getattr(meta, "_gdn_split_plan", None)
                need(info is not None, "metadata builder did not bind this mixed step")
                s, p, offsets = info
                route = "contiguous" if offsets is not None else "interleaved"
                shape = [s, p, route]
                need(active.setdefault("shape", shape) == shape, "inconsistent layer partition")
            active["layers"].append(i)
        # One call only. Never retry a stateful layer after any exception.
        return patched(self, *args, **kwargs)

    donor._forward_core = receiver._forward_core = checked
    bound = inventory(table, donor, receiver, checked)
    need(all(bound[i] is prior[i] for i in LAYERS), "dispatcher instances replaced")
    emit("bound", layers=list(LAYERS), receiver=receiver.__name__)

    @wraps(run)
    def execute(scheduler_output, *args, **kwargs):
        nonlocal active, warmed, mixed_number
        counts = scheduler_output.num_scheduled_tokens
        spec = scheduler_output.scheduled_spec_decode_tokens or {}
        if (warmed and not spec) or not any(n > 2 for n in counts.values()):
            return run(scheduler_output, *args, **kwargs)
        need(active is None, "overlapping worker calls")
        mixed_number += bool(spec)
        kind = "mixed" if spec else "prefill"
        active = dict(event=kind, step=mixed_number, layers=[], scheduled=sum(counts.values()),
                      requests=len(counts), spec=len(spec))
        try:
            result = run(scheduler_output, *args, **kwargs)
            need(sorted(active["layers"]) == list(LAYERS), "missing live GDN calls")
            if spec:
                need(sum(active["shape"][:2]) == active["scheduled"], "scheduled rows changed")
            emit(**active)
            warmed = True
            return result
        except Exception as exc:
            emit("failure", phase=kind, step=mixed_number, layers=active["layers"],
                 error=type(exc).__name__)
            raise
        finally:
            active = None

    runner.execute_model = execute


def attach(worker, mode, root, every):
    import torch
    from vllm import forward_context
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as target
    from vllm_ascend.ops.gdn import AscendGatedDeltaNetAttention as donor
    import gdn_split_probe as probe

    patch = sys.modules.get("vllm_ascend.patch.worker.patch_qwen3_5")
    receiver = target.QwenGatedDeltaNetAttention
    need(patch is not None and patch._GDN_PATCH_TARGET is receiver, "Qwen worker patch not loaded")
    need(Path(probe.__file__).resolve().parent == Path(__file__).resolve().parent, "probe origin")
    hashes = {Path(m.__file__).name: digest(m.__file__) for m in (probe, target, patch, forward_context)}
    need(hashes == PINS, "unreviewed binding source")
    rank = torch.distributed.get_rank()
    root.mkdir(exist_ok=True, mode=0o700)
    file = (root / f"binding-{rank}.jsonl").open("x", encoding="utf-8", buffering=1)

    def emit(event, **fields):
        print(json.dumps(dict(event=event, rank=rank, **fields), separators=(",",":")), file=file)

    emit("init", mode=mode, every=every, pid=os.getpid(), sha=digest(__file__), native=hashes)
    bind(worker.model_runner, worker.vllm_config.compilation_config.static_forward_context,
         donor, receiver, forward_context.get_forward_context,
         lambda: probe.attach(worker, mode, root, every), emit)


def register():
    mode = os.environ.get("GDN_SPLIT_MODE")
    if not mode:
        return
    root = Path(os.environ.get("GDN_SPLIT_OUT", ""))
    every = int(os.environ.get("GDN_SPLIT_EVERY", "1"))
    need(mode in ("verify","candidate","observe") and root.is_absolute() and every >= 1,
         "mode, absolute directory and stride")
    need(all(version(n).split("+")[0] == "0.30.0" for n in ("vllm", "vllm-ascend")),
         "expected 0.30.0")
    from vllm_ascend.worker.worker import NPUWorker
    load = NPUWorker.load_model
    if getattr(load, "_gdn_split_bound", False):
        return
    need(not getattr(load, "_gdn_split_probe", False), "do not register both split hooks")

    @wraps(load)
    def load_model(worker, *args, **kwargs):
        result = load(worker, *args, **kwargs)
        attach(worker, mode, root, every)
        return result

    load_model._gdn_split_bound = True
    NPUWorker.load_model = load_model

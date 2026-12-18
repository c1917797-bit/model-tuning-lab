"""Opt-in deployment candidate. Only the GDN prefill facade changes by default."""
from functools import wraps
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path


PREFIX = "GDN_PREFILL_CANDIDATE"
HERE = Path(__file__).resolve().parent
SOURCES = {
    "gdn_prefill_probe": "d3b521ed8df2bb70a947c8d8504e7b29715006823563434037972e34e485336f",
    "gdn_split_probe": "9332ea42fd760c2a17e83eb22975ff70fbd95e6e48b0f48c99f4c632ea0c75a1",
    "audit_split": "deb5e786af5a32a063fcac648775b25e2f1b20cde702b4f77dbc3e67c747719a",
}


def need(condition, reason):
    if not condition:
        raise RuntimeError("GDN candidate: " + reason)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def implementation(name):
    path = HERE / (name + ".py")
    need(digest(path) == SOURCES[name], "dependency drift: " + name)
    module = import_module(name)
    need(Path(module.__file__).resolve() == path, "wrong module: " + name)
    return module


def optional_split(trace):
    if not trace:
        return None, None
    path = Path(trace)
    need(path.is_absolute() and path.is_dir(), "expected absolute split verification directory")
    audit = implementation("audit_split")
    result = audit.audit(path, "verify")
    need(result["full_recorded_transform_check"] and result["continuous_steps"] > 0
         and result["plugin"] == SOURCES["gdn_split_probe"], "split verification incomplete")
    return implementation("gdn_split_probe"), result["traces"]


def split_hooks(t, gdn, split, active):
    from vllm.forward_context import get_forward_context
    from vllm_ascend.ops import gdn_attn_builder
    builder = gdn_attn_builder.AscendGDNAttentionMetadataBuilder
    cls = gdn.AscendGatedDeltaNetAttention
    original, build = cls._forward_core, builder.build
    ops = Path(gdn.__file__).resolve().parent
    need(Path(gdn_attn_builder.__file__).resolve() == ops / "gdn_attn_builder.py"
         and original.__globals__ is vars(gdn) and build.__globals__ is vars(gdn_attn_builder),
         "conflicting split hook")
    scope = {}
    exec(split.source(ops), original.__globals__, scope)
    transformed = scope["_forward_core"]

    @wraps(build)
    def metadata(self, *args, **kwargs):
        meta = build(self, *args, **kwargs)
        step = active()
        if step is not None and step["mixed"]:
            meta._candidate_split = (step, split.plan(self, meta))
        return meta

    @wraps(original)
    def core(self, *args, **kwargs):
        step = active()
        if step is None or not step["mixed"]:
            return original(self, *args, **kwargs)
        table = get_forward_context().attn_metadata
        meta = table.get(self.prefix) if isinstance(table, dict) else None
        owner, info = getattr(meta, "_candidate_split", (None, None))
        if owner is not step or info is None:
            return original(self, *args, **kwargs)
        moves = split.Moves(t, meta, info, verify=False)
        # Disallow a second forward even if the transformed operation fails.
        result = transformed(self, *args, _moves=moves, **kwargs)
        if moves.splits == 6 and moves.merges == 1:
            step["split"] = True
        return result

    builder.build = metadata
    cls._forward_core = core


def install(runner, owner, t, norm, layout, dest, identity, arm_split=None):
    original, run = owner.fla_gdn_prefill, runner.execute_model
    need(not dest.exists(), "use a fresh receipt directory")
    step = None
    recorded = False

    @wraps(original)
    def adapter(q, k, v, g, beta, initial_state, scale, prebuilt_meta, fused_fwd):
        if step is None or layout.bypass_reason(t, q, k, v, g, beta, initial_state, prebuilt_meta):
            return original(q, k, v, g, beta, initial_state, scale, prebuilt_meta, fused_fwd)
        # No retry on failure. Native GDN still handles gather and scatter.
        result = layout.head_first(t, norm, q, k, v, g, beta, initial_state,
                                   scale, prebuilt_meta, fused_fwd)
        if not recorded and step["hit"] is None:
            step["hit"] = dict(q=list(q.shape), v=list(v.shape), state=list(initial_state.shape),
                               output_dtype=str(result[0].dtype), state_dtype=str(result[1].dtype))
        return result

    @wraps(run)
    def execute(scheduler_output, *args, **kwargs):
        nonlocal step, recorded
        counts = scheduler_output.num_scheduled_tokens
        need(step is None, "overlapping worker steps")
        if not any(n > 2 for n in counts.values()):
            return run(scheduler_output, *args, **kwargs)
        step = dict(hit=None, mixed=bool(scheduler_output.scheduled_spec_decode_tokens), split=False)
        try:
            result = run(scheduler_output, *args, **kwargs)
            if (not recorded and step["hit"] is not None
                    and (arm_split is None or step["split"])):
                receipt = dict(**identity, event="first_returned_step", requests=len(counts),
                               scheduled=sum(counts.values()), head_first=True, split=step["split"],
                               **step["hit"])
                with dest.open("x", encoding="utf-8") as file:
                    print(json.dumps(receipt, sort_keys=True), file=file)
                recorded = True
            return result
        finally:
            step = None

    if arm_split is not None:
        arm_split(lambda: step)
    owner.fla_gdn_prefill = staticmethod(adapter)
    runner.execute_model = execute


def attach(worker, root, trace):
    import torch
    from vllm.distributed import get_pcp_group
    from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
    from vllm_ascend.device import device_op
    from vllm_ascend.ops import gdn

    need(torch.distributed.get_world_size() == 4 and get_pcp_group().world_size == 1, "TP4, PCP1")
    rank = torch.distributed.get_rank()
    owner = gdn.DeviceOperator
    need(owner is device_op.BaseDeviceAdaptor and owner.fla_gdn_prefill.__globals__ is vars(device_op),
         "unexpected device adaptor or competing FLA hook")
    layout = implementation("gdn_prefill_probe")
    native = dict(device_op=digest(device_op.__file__), gdn=digest(gdn.__file__),
                  norm=digest(inspect.getsourcefile(l2norm_fwd)))
    need(native["device_op"] == layout.PINS["device_op"] and native["gdn"] == layout.PINS["gdn"]
         and native["norm"] in layout.PINS["norm"], "native implementation changed")
    split, proof = optional_split(trace)
    root.mkdir(mode=0o700, exist_ok=True)
    identity = dict(rank=rank, pid=os.getpid(), native=native, plugin=digest(__file__),
                    layout=SOURCES["gdn_prefill_probe"], split_proof=proof)
    install(worker.model_runner, owner, torch, l2norm_fwd, layout,
            root / f"gdn-candidate-{rank}.json", identity,
            (lambda active: split_hooks(torch, gdn, split, active)) if split else None)


def register():
    enabled = os.environ.get(PREFIX)
    if enabled in (None, "", "0"):
        return
    root = Path(os.environ.get(PREFIX + "_OUT", ""))
    trace = os.environ.get(PREFIX + "_SPLIT_TRACE")
    need(enabled == "1" and root.is_absolute(), "enable with 1 and a new absolute receipt directory")
    need(not (os.environ.get("GDN_PREFILL_MODE") or os.environ.get("GDN_SPLIT_MODE")),
         "do not combine with diagnostic GDN hooks")
    need(all(version(n).split("+")[0] == "0.30.0" for n in ("vllm", "vllm-ascend")),
         "expected vLLM and Ascend 0.30.0")
    from vllm_ascend.worker.worker import NPUWorker
    load = NPUWorker.load_model
    if getattr(load, "_gdn_candidate", False):
        return

    @wraps(load)
    def load_model(worker, *args, **kwargs):
        result = load(worker, *args, **kwargs)
        attach(worker, root, trace)
        return result

    load_model._gdn_candidate = True
    NPUWorker.load_model = load_model

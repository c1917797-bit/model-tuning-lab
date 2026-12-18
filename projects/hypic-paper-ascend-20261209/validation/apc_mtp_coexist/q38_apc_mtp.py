"""Q32 qualification only. No scheduler, GDN state, MTP or attention-page edits.

The eligible range is the public suffix left after native APC. Test compact
layer-zero work against the original complete call *before* handing the result
to its consumer. This intentionally pays for both paths and cannot time a gain.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import ctypes
import json
import os
from pathlib import Path
import struct

APC, END, PROMPT = 16128, 16384, 32768
WIDTH = END - APC
INPUTS = "d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99"
CONFIG = "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab"
TOKENIZER = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
MODULES = ("input_layernorm", "in_proj_qkvz", "in_proj_ba")


def require(ok, label):
    if not ok:
        raise RuntimeError("APC/MTP Q32: " + label)


def digest(ids):
    return sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def fixture(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == INPUTS, "changed workload")
    packet = json.loads(raw)
    rows = packet["warmup"] + packet["requests"]
    prefix = rows[0][:END]
    require(len(packet["warmup"]) == 2 and len(rows) == 34 and packet["prefix_tokens"] == END
            and all(len(r) == PROMPT and r[:END] == prefix for r in rows), "unexpected shared span")
    return frozenset(map(digest, rows)), tuple(prefix[APC:])


@dataclass(frozen=True)
class Span:
    rid: str
    prompt: str
    slot: int
    packed: int


def select(new, batch, offsets, counts, allowed):
    """Use actual runner order, after the backend has re-packed the batch."""
    result = []
    for req in new:
        if (req.num_computed_tokens != APC or counts.get(req.req_id, 0) < WIDTH
                or getattr(req, "lora_request", None) is not None
                or getattr(req, "mm_features", None) or getattr(req, "prompt_embeds", None) is not None):
            continue
        ids = req.prompt_token_ids
        if ids is None or len(ids) != PROMPT:
            continue
        identity = digest(ids)
        if identity not in allowed:
            continue
        slot = batch.req_id_to_index[req.req_id]
        begin, end = int(offsets[slot]), int(offsets[slot+1])
        require(batch.req_ids[slot] == req.req_id and int(batch.num_computed_tokens_cpu[slot]) == APC
                and begin >= 0 and end-begin == counts[req.req_id], "packed request mismatch")
        result.append(Span(req.req_id, identity, slot, begin))
    return sorted(result, key=lambda span: span.packed)


def equal(x, y):
    import torch
    return (x.shape == y.shape and x.dtype == y.dtype and x.device == y.device
            and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)))


def compact(x, starts, cached, call):
    """Preserve decode, draft, other prompts and any padded rows in their original order."""
    import torch
    cursor = 0
    cold = []
    for start in starts:
        require(cursor <= start and start+WIDTH <= len(x), "overlapping or escaped span")
        cold.append(x[cursor:start])
        cursor = start+WIDTH
    cold.append(x[cursor:])
    lengths = [len(t) for t in cold]
    fresh = call(torch.cat(cold)) if sum(lengths) else None
    pieces = []
    cursor = 0
    for i, size in enumerate(lengths):
        if size:
            pieces.append(fresh[cursor:cursor+size])
            cursor += size
        if i < len(starts):
            pieces.append(cached)
    return torch.cat(pieces)  # never expose mutable snapshot storage


@contextmanager
def temporary_forward(module, replacement):
    missing = object()
    old = vars(module).get("forward", missing)
    module.forward = replacement
    try:
        yield
    finally:
        if old is missing:
            del module.forward
        else:
            module.forward = old


def qualify(modules, cache, starts, count, forward):
    """Publish after a successful whole forward. Only exact modules can be served."""
    import torch
    building = not cache
    pending, checks = {}, {}

    def intercept(name, module):
        native = module.forward
        norm = name == MODULES[0]

        def run(x):
            require(name not in checks and x.ndim == 2 and len(x) == count, "module geometry")
            output = native(x)
            ref = output if norm else output[0]
            require((norm or (isinstance(output, tuple) and len(output) == 2 and output[1] is None))
                    and ref.ndim == 2 and len(ref) == count and ref.dtype == x.dtype, "projection ABI")
            if building:
                a = starts[0]
                source = x[a:a+WIDTH].detach().clone()
                value = ref[a:a+WIDTH].detach().clone()
                require(bool(source.isfinite().all()) and bool(value.isfinite().all()), "nonfinite publication")
                pending[name] = (source, value)
                checks[name] = "build"
                return output
            before, saved = cache[name]
            if not all(equal(x[i:i+WIDTH], before) for i in starts):
                checks[name] = "input_mismatch"
                return output

            def project(t):
                if norm:
                    return native(t)
                # Same local column GEMM as AscendUnquantizedLinearMethod.apply.
                # No second call through TP/custom communication or weight switching.
                return torch.ops.vllm.unquantized_gemm(t, module.weight, None)

            candidate = compact(x, starts, saved, project)
            if not equal(candidate, ref):
                checks[name] = "frame_mismatch"
                return output
            checks[name] = "served_exact"
            return candidate if norm else (candidate, None)
        return run

    with ExitStack() as stack:
        for name, module in modules.items():
            stack.enter_context(temporary_forward(module, intercept(name, module)))
        result = forward()
    require(set(checks) == set(MODULES), "missing layer-zero calls")
    if building:
        cache.update(pending)
    return result, checks


def bind(runner, group):
    cfg = runner.vllm_config
    p, spec, cache = cfg.parallel_config, runner.speculative_config, runner.cache_config
    require(p.tensor_parallel_size == group.world_size == 4 and p.pipeline_parallel_size == p.data_parallel_size == 1
            and getattr(p, "prefill_context_parallel_size", 1) == getattr(p, "decode_context_parallel_size", 1) == 1,
            "single-node TP4 required")
    require(cache.enable_prefix_caching and cache.mamba_cache_mode == "align"
            and spec is not None and spec.method in ("mtp", "qwen3_5_mtp") and spec.num_speculative_tokens == 1
            and cfg.scheduler_config.enable_chunked_prefill and cfg.scheduler_config.max_num_seqs == 32
            and str(runner.compilation_config.cudagraph_mode) == "FULL_DECODE_ONLY"
            and not runner.compilation_config.pass_config.enable_sp and not runner.model_config.enforce_eager
            and cfg.lora_config is None and cfg.kv_transfer_config is None
            and cfg.model_config.quantization is None and str(cfg.model_config.dtype) == "torch.bfloat16",
            "expected native BF16 APC align, MTP1 and decode graph")
    model = Path(cfg.model_config.model)
    require(sha256((model/"config.json").read_bytes()).hexdigest() == CONFIG
            and sha256((model/"tokenizer.json").read_bytes()).hexdigest() == TOKENIZER, "model identity")
    layers = getattr(runner.model, "language_model", runner.model).model.layers
    require(len(layers) == 64 and layers[0].layer_type == "linear_attention", "Qwen3.8 layer map")
    layer = layers[0]
    modules = {MODULES[0]: layer.input_layernorm}
    for name in MODULES[1:]:
        mod = getattr(layer.linear_attn, name)
        require(not mod.gather_output and mod.bias is None and mod.weight.ndim == 2
                and mod.weight.dtype == cfg.model_config.dtype, "expected local unquantized column")
        modules[name] = mod
    return modules


def attach(runner):
    import torch
    from vllm.distributed import get_tp_group
    from vllm.forward_context import get_forward_context

    group = get_tp_group()
    rank = group.rank_in_group
    modules = bind(runner, group)
    allowed, tail = fixture(Path(os.environ["Q38_APC_MTP_INPUTS"]))
    folder = Path(os.environ["Q38_APC_MTP_DIR"])
    require(folder.is_absolute() and folder.is_dir(), "missing private evidence directory")
    trace = (folder/f"rank-{rank}.jsonl").open("x", encoding="utf-8", buffering=1)

    def emit(event, **details):
        trace.write(json.dumps(dict(event=event, rank=rank, pid=os.getpid(), **details))+"\n")

    device = ctypes.c_int32(-1)
    logical = torch.npu.current_device()
    rc = ctypes.CDLL("libascendcl.so").aclrtGetPhyDevIdByLogicDevId(logical, ctypes.byref(device))
    require(rc == 0 and device.value >= 0, "physical device mapping")
    emit("init", logical=logical, physical=device.value, source=sha256(Path(__file__).read_bytes()).hexdigest(),
         inputs=INPUTS, tail=digest(tail), apc=APC, end=END, graph="FULL_DECODE_ONLY", mtp=1)
    cache = {}
    execute, forward = runner.execute_model, runner._model_forward
    pending = None

    @wraps(execute)
    def step(scheduler_output, *args, **kw):
        nonlocal pending
        require(pending is None, "parallel execution unsupported")
        if scheduler_output.scheduled_new_reqs and not scheduler_output.scheduled_encoder_inputs:
            pending = scheduler_output
        try:
            return execute(scheduler_output, *args, **kw)
        finally:
            pending = None

    @wraps(forward)
    def call(num_tokens_padded, input_ids=None, positions=None, intermediate_tensors=None,
             inputs_embeds=None, **kw):
        nonlocal pending

        def original():
            return forward(num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds, **kw)

        schedule, pending = pending, None
        if schedule is None or intermediate_tensors is not None:
            return original()
        # vLLM's multimodal runner can itself embed ordinary text even when no
        # user supplied soft tokens. Only accept that actual runner-owned buffer.
        if inputs_embeds is not None and (
                not getattr(runner, "supports_mm_inputs", False)
                or getattr(runner, "enable_prompt_embeds", False)
                or getattr(runner.input_batch, "req_prompt_embeds", None)
                or inputs_embeds.ndim != 2 or inputs_embeds.shape[0] != num_tokens_padded
                or inputs_embeds.data_ptr() != runner.inputs_embeds.gpu.data_ptr()):
            return original()
        ctx = get_forward_context()
        mode = ctx.cudagraph_runtime_mode
        if (getattr(ctx, "capturing", False) or getattr(mode, "name", str(mode)) != "NONE"
                or torch.npu.is_current_stream_capturing()):
            return original()
        spans = select(schedule.scheduled_new_reqs, runner.input_batch, runner.query_start_loc.np,
                       schedule.num_scheduled_tokens, allowed)
        if not spans:
            return original()
        ids = input_ids if input_ids is not None else runner.input_ids.gpu[:num_tokens_padded]
        require(ids.ndim == 1 and positions is not None and positions.shape[-1] == num_tokens_padded,
                "position or token layout")
        for span in spans:
            a = span.packed
            require(a+WIDTH <= num_tokens_padded and tuple(ids[a:a+WIDTH].tolist()) == tail
                    and all(line == list(range(APC, END))
                            for line in positions.reshape(-1, num_tokens_padded)[:, a:a+WIDTH].tolist()),
                    "wrong live span")
        result, checks = qualify(modules, cache, [s.packed for s in spans], num_tokens_padded, original)
        emit("build" if checks[MODULES[0]] == "build" else "trial",
             spans=[vars(s) for s in spans], checks=checks, width=num_tokens_padded,
             spec_requests=len(schedule.scheduled_spec_decode_tokens))
        return result

    runner.execute_model, runner._model_forward = step, call


def register():
    if not os.environ.get("Q38_APC_MTP_DIR"):
        return
    require(all(version(k).split("+")[0] == "0.30.0" for k in ("vllm", "vllm-ascend")),
            "expected 0.30.0")
    import vllm_ascend.ops
    from vllm_ascend.worker.worker import NPUWorker
    native = NPUWorker.load_model
    if getattr(native, "_q38_apc_mtp", False):
        return

    @wraps(native)
    def load(worker, *args, **kwargs):
        result = native(worker, *args, **kwargs)
        attach(worker.model_runner)
        return result

    load._q38_apc_mtp = True
    NPUWorker.load_model = load

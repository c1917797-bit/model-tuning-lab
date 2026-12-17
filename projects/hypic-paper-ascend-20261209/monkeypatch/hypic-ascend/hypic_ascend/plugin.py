"""Install one opt-in worker hook. Do not initialize torch on the OFF path."""
from functools import lru_cache, wraps
import hashlib
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import tempfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def source_hash():
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(path.relative_to(root).as_posix().encode() + b"\0" + bytes.fromhex(sha(path)))
    return h.hexdigest()


def adapter_for(vllm, ascend):
    from .adapters import v023, v030
    versions = {s.split("+")[0] for s in (vllm, ascend)}
    for adapter in (v023, v030):
        if versions == {adapter.VERSION}:
            return adapter
    raise RuntimeError(f"No reviewed HYPIC adapter for vLLM {vllm}, vLLM-Ascend {ascend}")


def load_contract():
    adapter = adapter_for(version("vllm"), version("vllm-ascend"))
    import vllm_ascend.ops
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    from vllm_ascend.worker.worker import NPUWorker
    from vllm_ascend.ops import gdn, gdn_attn_builder
    objects = dict(runner=NPUModelRunner, worker=NPUWorker, gdn=gdn, builder=gdn_attn_builder)
    for name, pin in adapter.PINS.items():
        path = inspect.getsourcefile(objects[name])
        if not path or sha(path) != pin:
            raise RuntimeError(f"Unreviewed {name} in {adapter.VERSION}: {path}")
    if not callable(getattr(NPUModelRunner, "_model_forward", None)):
        raise RuntimeError("V1 forward entry is missing")
    return adapter, NPUWorker


def flag(name, default="0"):
    value = os.getenv(name, default)
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def settings(runner, adapter):
    vcfg = runner.vllm_config
    model = Path(runner.model_config.model).resolve()
    cfg = sha(model / "config.json")
    tok = sha(model / "tokenizer.json")
    reviewed = {
        "69db4eb7196bc8190813231b3018ca05d8c2e3abc7b1af19d55c157af44a9d9c":
            "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab":
            "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    }
    if reviewed.get(cfg) != tok or str(runner.model_config.dtype) != "torch.bfloat16":
        raise RuntimeError("HYPIC requires the reviewed local BF16 Qwen snapshot and tokenizer")
    tokenizer = getattr(runner.model_config, "tokenizer", None)
    if tokenizer and sha(Path(tokenizer) / "tokenizer.json") != tok:
        raise RuntimeError("different serving tokenizer")
    if (getattr(vcfg, "kv_transfer_config", None) is not None
            or getattr(vcfg, "lora_config", None) is not None
            or getattr(vcfg.model_config, "quantization", None) is not None
            or vcfg.scheduler_config.max_num_seqs > adapter.MAX_BATCH):
        raise RuntimeError("unsupported sharing, LoRA, quantization or maximum batch size")
    mapping = os.getenv("HYPIC_PHYSICAL_NPUS")
    devices = [int(s) for s in mapping.split(",")] if mapping is not None else None
    if devices is not None and (len(devices) != 4 or len(set(devices)) != 4 or min(devices) < 0):
        raise ValueError("four unique physical devices in rank order required")
    entries = int(os.getenv("HYPIC_CACHE_ENTRIES", "4"))
    cap = int(os.getenv("HYPIC_CACHE_MIB", "1536"))
    public = frozenset(filter(None, os.getenv("HYPIC_PUBLIC_SHA256", "").split(",")))
    if any(len(s) != 64 or set(s) - set("0123456789abcdef") for s in public):
        raise ValueError("invalid HYPIC_PUBLIC_SHA256")
    mode = os.getenv("HYPIC_MODE", "projection" if adapter.VERSION == "0.30.0" else "v2p2")
    if mode not in ("projection", "v2p2") or mode == "projection" and adapter.VERSION != "0.30.0":
        raise ValueError("unsupported HYPIC_MODE for the selected adapter")
    return dict(adapter=adapter.VERSION, mode=mode, mtp=adapter.check(runner), physical_npus=devices,
                upstream=adapter.PINS, model_revision=cfg, model_config_sha256=cfg, tokenizer_sha256=tok,
                image_sha256=hashlib.sha256(json.dumps(adapter.PINS, sort_keys=True).encode()).hexdigest(),
                receipt_root=os.environ["HYPIC_RECEIPTS"], qualify=flag("HYPIC_VERIFY", "1"),
                public=public, trusted=flag("HYPIC_TRUSTED_WARM"), max_segment_tokens=16384,
                max_capsules=entries, capsule_cache_bytes=cap * 1024**2, enable_batch=True,
                native_decode_graphs=not runner.model_config.enforce_eager,
                allow_native_prefix=bool(vcfg.cache_config.enable_prefix_caching))


def install(worker_type, adapter):
    old_load = worker_type.load_model
    if getattr(old_load, "_hypic_ascend", None) == adapter.VERSION:
        return
    if getattr(old_load, "_hypic", False) or getattr(old_load, "_hypic_ascend", None):
        raise RuntimeError("conflicting HYPIC hooks")

    @wraps(old_load)
    def load(worker, *args, **kwargs):
        result = old_load(worker, *args, **kwargs)
        runner = worker.model_runner
        if hasattr(runner, "_hypic_bridge"):
            return result
        from .core.worker import WorkerHYPIC
        bridge = WorkerHYPIC(runner, settings(runner, adapter))
        execute, forward = runner.execute_model, runner._model_forward

        @wraps(execute)
        def run(scheduler_output, *a, **kw):
            return bridge.wrap_execute(execute, scheduler_output, *a, **kw)

        @wraps(forward)
        def call(num_tokens_padded, input_ids=None, positions=None, intermediate_tensors=None,
                 inputs_embeds=None, **kw):
            return bridge.wrap_forward(forward, num_tokens_padded, input_ids, positions,
                                       intermediate_tensors, inputs_embeds, **kw)

        runner._hypic_bridge = bridge
        runner.execute_model, runner._model_forward = run, call
        return result

    load._hypic_ascend = adapter.VERSION
    worker_type.load_model = load


def register():
    if not flag("HYPIC_ENABLE"):
        return
    if os.getenv("HYPIC_WORKER_CONFIG"):
        raise RuntimeError("remove the legacy HYPIC_WORKER_CONFIG before enabling this package")
    if not os.getenv("HYPIC_RECEIPTS"):
        os.environ["HYPIC_RECEIPTS"] = tempfile.mkdtemp(prefix="hypic-")
    adapter, worker_type = load_contract()
    install(worker_type, adapter)

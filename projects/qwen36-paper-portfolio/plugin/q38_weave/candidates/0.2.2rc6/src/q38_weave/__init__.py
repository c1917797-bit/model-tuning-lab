"""One vLLM entry point for the Qwen3.8-27B TP4 mixed-prefill plugin."""
from functools import wraps
import os
from pathlib import Path
import tempfile
from threading import RLock


def _profile(worker):
    # This is the service limit, not the current prompt or a scheduler batch.
    cfg = worker.vllm_config
    limit = worker.model_config.max_model_len
    if type(limit) is not int or limit not in (33280, 66048):
        raise RuntimeError(f"q38_weave requires max_model_len 33280 or 66048, got {limit}")
    if (cfg.parallel_config.tensor_parallel_size != 4 or
            cfg.scheduler_config.max_num_batched_tokens != 8064 or
            cfg.scheduler_config.max_num_seqs != 32 or worker.use_v2_model_runner):
        raise RuntimeError("q38_weave expects TP4, 8064 batched tokens, 32 sequences and v1 runner")
    model = worker.model_config.hf_text_config
    if (model.num_hidden_layers, model.hidden_size) != (64, 5120):
        raise RuntimeError("q38_weave requires the Qwen3.8-27B model geometry")
    return limit


def _activate(limit):
    from . import tw_live
    if not os.getenv("Q38_WEAVE_DIR"):
        base = Path(tempfile.mkdtemp(prefix="q38-weave-")).resolve()
        os.environ["Q38_WEAVE_DIR"] = str(base / "q38_weave")
    path = Path(os.environ["Q38_WEAVE_DIR"])
    if not path.is_absolute() or path.is_symlink():
        raise RuntimeError("Q38_WEAVE_DIR must be an absolute private directory")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.stat().st_mode & 0o077:
        raise RuntimeError("Q38_WEAVE_DIR must be private")
    os.environ.setdefault("Q38_WEAVE_MODE", "measure")
    tw_live.install(extended=limit == 66048)
    print(f"q38_weave 0.2.2rc6 max_model_len={limit} pid={os.getpid()} dir={path}", flush=True)


def register():
    # vLLM discovers all installed plugins when the allowlist is unset.
    # Stay inert on the stock path. Defer selection until the worker has its config.
    plugins = {item.strip() for item in os.getenv("VLLM_PLUGINS", "").split(",")}
    if "q38_weave" not in plugins:
        return
    from . import intake
    intake.register()
    from vllm_ascend.worker.worker import NPUWorker
    native = NPUWorker.init_device
    if getattr(native, "_q38_weave", False):
        return
    lock = RLock()
    selected = None

    @wraps(native)
    def initialize(worker, *args, **kwargs):
        nonlocal selected
        limit = _profile(worker)
        with lock:
            if selected is None:
                # A partially installed hook must never be retried in this process.
                selected = "failed"
                _activate(limit)
                selected = limit
            elif limit != selected:
                raise RuntimeError("Conflicting q38_weave profile or failed installation. Start a fresh worker.")
        return native(worker, *args, **kwargs)

    initialize._q38_weave = True
    NPUWorker.init_device = initialize

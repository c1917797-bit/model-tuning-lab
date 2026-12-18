"""Opt-in vLLM 0.30.0 CLI extension for same-position hybrid prefixes."""
from functools import wraps
from importlib.metadata import version
import logging
import os
from pathlib import Path
import tempfile

_LOG = logging.getLogger("vllm.hypic_prefix")
_OWNER = None


def _enable(args):
    global _OWNER
    if not all(version(k).split("+")[0] == "0.30.0" for k in ("vllm","vllm-ascend")):
        raise RuntimeError("--enable-hypic requires vLLM and vLLM-Ascend 0.30.0")
    if (args.tensor_parallel_size != 4 or args.pipeline_parallel_size != 1
            or args.data_parallel_size != 1 or getattr(args,"speculative_config",None)
            or getattr(args,"kv_transfer_config",None) or getattr(args,"enable_lora",False)
            or getattr(args,"api_server_count",1) not in (None,1)
            or getattr(args,"distributed_executor_backend",None) not in (None,"mp")
            or getattr(args,"nnodes",1) != 1):
        raise ValueError("HYPIC requires single-node TP4, one frontend, no MTP, transfer or LoRA")
    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")=="forkserver":
        raise RuntimeError("HYPIC requires spawn, not forkserver")
    if _OWNER is None:
        trace_dir = os.environ.get("HYPIC_TRACE_DIR")
        if trace_dir:
            directory = Path(trace_dir).resolve()
            directory.mkdir(mode=0o700, exist_ok=False)
            _OWNER = directory
        else:
            _OWNER = tempfile.TemporaryDirectory(prefix="vllm-hypic-")
            directory = Path(_OWNER.name).resolve()
        aligned=bool(getattr(args,"enable_hypic_aligned",False))
        os.environ.update(X_PREFIX_DIR=str(directory),HYPIC_ACTIVE_PID=str(os.getpid()),
                          HYPIC_NATIVE_BOUNDARIES="1" if aligned else "0",
                          VLLM_USE_V2_MODEL_RUNNER="0",VLLM_WORKER_MULTIPROC_METHOD="spawn")
        _LOG.info("HYPIC enabled: TP4, automatic prefixes, 2 slots, APC and MTP off")
        if aligned:
            _LOG.info("HYPIC aligned admission: reuse native prefill boundaries only")
    args.enable_prefix_caching = False
    args.mamba_cache_mode = "none"
    args.async_scheduling = True
    # v0.30 caps the waiting allocation at the long-prefill threshold
    # before deciding whether a partial batch remainder may be consumed.
    # Preserve a deliberate aligned native cap on both sides of the test.
    from .scheduler import fixed_boundary
    if not (getattr(args,"enable_hypic_aligned",False)
            and getattr(args,"enable_chunked_prefill",None) is False
            and fixed_boundary(getattr(args,"long_prefill_token_threshold",0))):
        args.enable_chunked_prefill = True


def _runtime():
    import vllm_ascend.ops
    from vllm_ascend.worker.worker import NPUWorker
    from .scheduler import install
    install()
    load = NPUWorker.load_model
    if getattr(load,"_prefix_hook",False):
        return

    @wraps(load)
    def connect(worker, *args, **kwargs):
        result = load(worker,*args,**kwargs)
        from .boundary import attach
        attach(worker.model_runner)
        return result

    connect._prefix_hook = True
    NPUWorker.load_model = connect


def register():
    # AsyncEngineArgs.add_cli_args loads general plugins just before invoking
    # EngineArgs.add_cli_args. The latter is a staticmethod in 0.30.0.
    if version("vllm").split("+")[0]!="0.30.0":
        return
    from vllm.engine.arg_utils import EngineArgs
    add = EngineArgs.add_cli_args
    if not getattr(add,"_hypic_flag",False):
        parse = EngineArgs.from_cli_args.__func__

        @wraps(add)
        def options(parser):
            parser = add(parser)
            modes = parser.add_mutually_exclusive_group()
            modes.add_argument("--enable-hypic",action="store_true",
                               help="Use HYPIC auto prefix reuse (Ascend Qwen3.8 TP4, replaces APC)")
            modes.add_argument("--enable-hypic-aligned",action="store_true",
                               help="Use HYPIC only at native prefill chunk boundaries (Ascend TP4)")
            return parser

        @wraps(parse)
        def configure(cls,args):
            if getattr(args,"enable_hypic",False) or getattr(args,"enable_hypic_aligned",False):
                _enable(args)
                _runtime()
            return parse(cls,args)

        options._hypic_flag = True
        EngineArgs.add_cli_args = staticmethod(options)
        EngineArgs.from_cli_args = classmethod(configure)
    if os.environ.get("HYPIC_ACTIVE_PID") and os.environ.get("X_PREFIX_DIR"):
        _runtime()

"""One opt-in, service-local HYPIC specialization for a public segment at offset 0."""
from functools import wraps
from importlib.metadata import version
import os


def register():
    if os.environ.get("X_PREFIX_ENABLE") != "1":
        return
    if not all(version(k).split("+")[0] == "0.30.0" for k in ("vllm", "vllm-ascend")):
        raise RuntimeError("hypic_prefix was built for the 0.30.0 yyp runner")
    import vllm_ascend.ops
    from vllm_ascend.worker.worker import NPUWorker
    from .scheduler import install
    install()
    load = NPUWorker.load_model
    if getattr(load, "_prefix_hook", False):
        return

    @wraps(load)
    def connect(worker, *args, **kwargs):
        result = load(worker, *args, **kwargs)
        from .boundary import attach
        attach(worker.model_runner)
        return result

    connect._prefix_hook = True
    NPUWorker.load_model = connect

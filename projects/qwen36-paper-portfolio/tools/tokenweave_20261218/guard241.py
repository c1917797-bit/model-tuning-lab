"""Conditional 64K workspace admission after graph capture, diagnostic only."""
from functools import wraps
import json
import os


def install_admission(worker, runner, live, torch):
    original_install = live._install_stream
    warmup = worker.compile_or_warm_up_model
    if getattr(original_install, "_post_guard241", False):
        return
    active = False

    @wraps(original_install)
    def install(extended):
        nonlocal active
        if not extended or os.environ.get("Q38_WEAVE_MODE") != "measure" or active:
            raise RuntimeError("expected first Q64 measure install")
        native = runner.profile_run
        result = original_install(extended)
        if getattr(runner.profile_run, "__wrapped__", None) is not native:
            raise RuntimeError("unknown startup probe")
        # Use the stock dry run for the native path. Test the separate mixed
        # workspace on the real device with actual KV and graphs already live.
        runner.profile_run = native
        active = True
        return result

    @wraps(warmup)
    def post(self, *args, **kwargs):
        if not active or self.model_config.max_model_len != 66048:
            raise RuntimeError("wrong admission target")
        cfg = self.cache_config
        model = self.model_runner
        if (cfg.num_gpu_blocks_override is not None or cfg.kv_cache_memory_bytes is not None
                or cfg.gpu_memory_utilization != 0.94 or model.max_num_tokens != 8064):
            raise RuntimeError("unexpected capacity settings")
        result = warmup(self, *args, **kwargs)
        unit = 8064 * 5120 * 2 * 6
        torch.npu.synchronize()
        torch.npu.empty_cache()
        before, total = torch.npu.mem_get_info()
        if before < 2 * unit + (8 << 20):
            raise RuntimeError("insufficient free device memory after warmup")
        scratch = torch.empty(2 * unit, device=model.device, dtype=torch.uint8)
        try:
            if scratch.numel() != 2 * unit:
                raise RuntimeError("workspace size")
            during = torch.npu.mem_get_info()[0]
        finally:
            del scratch
            torch.npu.empty_cache()
        released = torch.npu.mem_get_info()[0]
        print("weave-post-guard241", json.dumps(dict(pid=os.getpid(), total=total,
              before=before, during=during, released=released, probe=2*unit)), flush=True)
        return result

    install._post_guard241 = True
    live._install_stream = install
    worker.compile_or_warm_up_model = post

"""Hold a fixed buffer during the native dry run only. Diagnostic A arm."""
from functools import wraps
import os

BYTES = 6*8064*5120*2


def register():
    if os.getenv("Q38_CAPACITY_CONTROL")!="1":
        return
    if os.getenv("Q38_WEAVE_DIR") or not os.getenv("Q38_WAVE"):
        raise RuntimeError("capacity control must run on the native wave arm")
    import torch
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    original = NPUModelRunner.profile_run
    if getattr(original, "_capacity_probe", False):
        return

    @wraps(original)
    def profile(self,*args,**kwargs):
        if self.max_num_tokens<8064:
            raise RuntimeError("unexpected batch geometry")
        scratch = torch.empty(BYTES,dtype=torch.uint8,device=self.device)
        try:
            print("native-capacity-control",BYTES,flush=True)
            return original(self,*args,**kwargs)
        finally:
            del scratch

    profile._capacity_probe = True
    NPUModelRunner.profile_run = profile

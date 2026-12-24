"""Exercise plugin discovery + production hook registration only. No NPU or model."""
import importlib.metadata as md
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch


def check(limit):
    from vllm_ascend.worker.worker import NPUWorker
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    eps=[x for x in md.entry_points(group="vllm.general_plugins") if x.name=="q38_weave"]
    assert len(eps)==1 and eps[0].dist.version=="0.2.0"
    register=eps[0].load()
    worker=NS(use_v2_model_runner=False,model_config=NS(max_model_len=limit,
        hf_text_config=NS(num_hidden_layers=64,hidden_size=5120)),
        vllm_config=NS(parallel_config=NS(tensor_parallel_size=4),
                       scheduler_config=NS(max_num_batched_tokens=8064,max_num_seqs=32)))
    loader=NPUModelRunner.load_model
    forward=NPUModelRunner._model_forward
    # Stub device creation only. Do not initialize a device or run the model.
    with patch.object(NPUWorker,"init_device",lambda self: "skipped"):
        with patch.dict(os.environ,VLLM_PLUGINS="ascend"):
            native=NPUWorker.init_device
            register()
            assert native is NPUWorker.init_device
        with patch.dict(os.environ,VLLM_PLUGINS="ascend,q38_weave"):
            register()
            hook=NPUWorker.init_device
            register()
            assert hook is NPUWorker.init_device and hook is not native
            assert hook(worker)=="skipped"
            assert NPUModelRunner._model_forward is not forward and NPUModelRunner._model_forward._woven
            triple=NPUWorker.load_model._vtc22
            assert triple[0]==os.environ["Q38_WEAVE_MODE"] and triple[2] is (limit==66048)
            assert (NPUModelRunner.load_model is loader)==(limit==33280)
            assert bool(getattr(NPUModelRunner.load_model,"_resident38",False))==(limit==66048)
            assert hook(worker)=="skipped"
            for bad in [65536,33280 if limit==66048 else 66048]:
                worker.model_config.max_model_len=bad
                try:
                    hook(worker)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("ambiguous profile")
    print("HOOK_OK",limit,os.environ.get("Q38_WEAVE_MODE","measure"),"no_device")


if __name__=="__main__":
    check(int(sys.argv[1]))

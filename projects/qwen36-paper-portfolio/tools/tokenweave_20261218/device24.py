"""Run the same four-rank plan after initializing the stock Triton device properties."""
from pathlib import Path
import runpy
import sys
import cause24 as base
import conv24
from state24 import digest

HERE=Path(__file__).resolve().parent
original_plan=base.plan
original_identity=conv24.native_identity


def plan(h,f):
    doc=original_plan(h,f)
    doc.pop("pin")
    for k in ("retry24.py","retry24_owner.sh","device24.py","device24_owner.sh"):
        doc["sources"][k]=digest(HERE/k)
    return dict(doc,pin=base.identity(doc))


def identify():
    # The installed device adaptor imports submodules of ops. Starting
    # directly at device_op created a circular import in the first attempt.
    from vllm_ascend.ops import gdn
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
    init_device_properties_triton()
    assert gdn is conv24._native()
    return original_identity()


if __name__=="__main__":
    base.plan=plan
    if sys.argv[1]=="run":
        conv24.native_identity=identify
    runpy.run_path(str(HERE/"tail24.py"),run_name="__main__")

"""Use the execution device selected by vLLM. Physical IDs are telemetry only."""
import ctypes
from typing import NamedTuple
import warnings


class Binding(NamedTuple):
    rank: int
    logical: int
    physical: int | None


def physical(logical):
    """Ask the live ACL runtime. Never infer host ordinal from rank or env strings."""
    value = ctypes.c_int32(-1)
    try:
        query = ctypes.CDLL("libascendcl.so").aclrtGetPhyDevIdByLogicDevId
        query.argtypes = (ctypes.c_int32, ctypes.POINTER(ctypes.c_int32))
        query.restype = ctypes.c_int32
        status = query(logical, ctypes.byref(value))
    except (OSError, AttributeError):
        status = None
    if status != 0 or value.value < 0:
        warnings.warn(f"q38_weave: physical NPU ID unavailable for logical {logical} "
                      f"(ACL status {status}). Using the active vLLM device.", RuntimeWarning, stacklevel=2)
        return None
    return value.value


def ensure_current(torch, logical, runner_device=None):
    """Never reuse an index tensor or stream after a worker device switch."""
    if torch.npu.current_device() != logical:
        raise RuntimeError("q38_weave: worker NPU changed after binding")
    if runner_device is not None:
        dev = torch.device(runner_device) if isinstance(runner_device, str) else runner_device
        if dev.type != "npu" or dev.index not in (None, logical):
            raise RuntimeError(f"q38_weave: runner {dev} disagrees with active npu:{logical}")


def binding(torch, group, runner_device=None):
    """Call after init_device. The distributed rank names files, never devices."""
    rank = group.rank_in_group
    if (group.world_size != 4 or type(rank) is not int or rank not in range(4)
            or torch.distributed.get_world_size() != 4 or torch.distributed.get_rank() != rank):
        raise RuntimeError("q38_weave: expected one TP4 group with matching global ranks")
    logical = torch.npu.current_device()
    if type(logical) is not int or not 0 <= logical < torch.npu.device_count():
        raise RuntimeError(f"q38_weave: invalid logical NPU {logical!r}")
    ensure_current(torch, logical, runner_device)
    return Binding(rank, logical, physical(logical))

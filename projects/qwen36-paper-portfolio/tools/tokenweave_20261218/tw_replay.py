"""Post-service, fresh private torchrun TP4 HCCL replay. Never load into vLLM."""
import argparse
from datetime import timedelta
from importlib.metadata import version
import json
import os
from pathlib import Path

import audit_tw
import tw_capture as source


def compare(actual, reference):
    import numpy as np
    wrong = actual != reference
    count = int(np.count_nonzero(wrong))
    return dict(bad=count, first=int(wrong.argmax()) if count else None)


def evaluate(x, y, reduce):
    """Fixed order on all ranks, even after a mismatch. No data-dependent collective."""
    import numpy as np
    outcomes = []
    # Algorithm 1 line 15. cuts(n) supplies the trailing half-minus-offset
    # lengths. Feed the LONGER prefix to the first HCCL call.
    prefix_lengths = [len(x) - tail for tail in source.cuts(len(x))]
    for cut in [None, None]+prefix_lengths:
        if cut is None:
            value = reduce(x)
        else:
            value = np.concatenate((reduce(x[:cut]), reduce(x[cut:])), axis=0)
        outcomes.append(dict(cut=cut, **compare(value, y)))
    return outcomes


def run(root, out, pinned):
    check = source.check
    rank = int(os.environ["RANK"])
    check(0 <= rank < 4 and os.environ["WORLD_SIZE"] == os.environ["LOCAL_WORLD_SIZE"] == "4"
          and int(os.environ["LOCAL_RANK"]) == rank and os.environ.get("TORCHELASTIC_RESTART_COUNT") == "0"
          and os.getenv("HCCL_DETERMINISTIC") == "true"
          and os.getenv("ASCEND_RT_VISIBLE_DEVICES") == "0,1,2,3", "not a fresh single-node TP4")
    check(out.is_dir() and not out.is_symlink() and (out.stat().st_mode & 0o077) == 0
          and not (out/f"rank-{rank}.json").exists(), "fresh private output required")
    plan = audit_tw.plan(root, hash_rank=rank)
    check(pinned == plan["plan_sha"] and all(f["native_agrees"] for f in plan["frames"]),
          "CPU plan or archived rank agreement")
    # Keep visible device scope and deterministic mode under the launcher.
    for name in source.ENV:
        value = plan["frames"][0]["env"][name]
        check(all(f["env"][name] == value for f in plan["frames"]), "configuration changed")
        if name not in ("HCCL_DETERMINISTIC", "ASCEND_RT_VISIBLE_DEVICES"):
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        check(os.getenv(name) == value, "replay environment "+name)
    check(version("torch-npu") == "2.10.0.post7", "runtime version")
    import numpy as np
    import torch
    import torch_npu  # noqa: F401   # register HCCL and NPU
    from torch import distributed as dist
    torch.npu.set_device(rank)
    physical = source.physical(rank)
    check(physical == rank + 2, "wrong physical mapping")
    folder = root / "q38_tokenweave" / f"rank-{rank}"
    data = {}
    for frame in plan["frames"]:
        step = frame["step"]
        for role in source.ROLES:
            data[step, role] = tuple(np.fromfile(folder / f"{step}-{role}-{key}.bin", dtype=np.int16)
                                     .reshape(frame["rows"], 5120) for key in ("x", "y"))
    result = dict(rank=rank, physical=physical, source=source.sha(__file__),
                  audit=source.sha(audit_tw.__file__), plan_sha=pinned, frames=[])
    dist.init_process_group("hccl", init_method="env://", timeout=timedelta(seconds=90))
    try:
        result["backend"] = str(dist.get_backend())
        check(result["backend"] == "hccl" and dist.get_world_size() == 4, "backend")

        def reduce(array):
            local = torch.from_numpy(array).view(torch.bfloat16).to(f"npu:{rank}")
            dist.all_reduce(local, op=dist.ReduceOp.SUM)
            return local.view(torch.int16).cpu().numpy()

        for frame in plan["frames"]:
            step = frame["step"]
            record = dict(step=step, rows=frame["rows"])
            for role in source.ROLES:
                record[role] = evaluate(*data[step, role], reduce)
            result["frames"].append(record)
    finally:
        dist.destroy_process_group()
    with (out / f"rank-{rank}.json").open("x") as f:
        print(json.dumps(result, allow_nan=False, sort_keys=True), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--plan-sha", required=True)
    a = p.parse_args()
    run(a.candidate, a.output, a.plan_sha)

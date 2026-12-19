"""Private TP4 replay for the Reformer FFN ablation and the two-stream control."""
import argparse
from datetime import timedelta
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LIB = Path(os.getenv("Q38_TW_LIB", HERE.parent / "tokenweave_20261218")).resolve()
sys.path.insert(1, str(LIB))
import ffn_flow
import tw_inputs
import tw_capture
import tw_stream
import audit_tw
from tw_capture import check, sha

STREAM_SHA = "883b933b7f85e8cef6cc87a3ca3eace4938a0da3954631e5571cb72e93aac60a"
FRAMES = [(17, 3, 7184), (35, 2, 7200), (48, 19, 7722), (55, 14, 7218)]
ARMS = ("native", "blocks", "weave", "weave_blocks")
CAP, WARM, PAIRS = 1536, 2, 8
OUTPUTS = ("res2", "norm2", "q")


def sequence(i):
    # Balanced Latin square, each arm in each position twice in eight pairs.
    pattern = (0, 1, 3, 2)
    return [ARMS[(x + i) % 4] for x in pattern]


def plan(root, rank=None):
    raw = tw_inputs.plan(root, hash_rank=rank)
    check([(f["step"], f["layer"], f["rows"]) for f in raw["frames"]] == FRAMES
          and all(f["native_agrees"] for f in raw["frames"]), "unexpected frame selection")
    libraries = (tw_inputs, tw_capture, audit_tw, tw_stream)
    pins = {Path(m.__file__).name: sha(m.__file__) for m in libraries}
    pins.update({name: sha(HERE / name) for name in
                 ("ffn_replay.py", "ffn_flow.py", "ffn_audit.py", "ffn_owner.sh")})
    check(pins["tw_stream.py"] == STREAM_SHA and tw_stream.FIELDS == ffn_flow.FIELDS,
          "stream version mismatch")
    config = dict(plan_sha=raw["plan_sha"], sources=pins, cap=CAP, warm=WARM,
                  pairs=PAIRS, arms=list(ARMS), projection_chain_only=True)
    config["pin"] = audit_tw.identity(config)
    return config, raw["frames"]


def failed(t, out, ref, fields):
    check(set(out) == set(fields), "unverified or missing projection")
    flags = []
    for key in fields:
        a, b = out[key], ref[key]
        check(a.shape == b.shape and a.dtype == b.dtype == t.bfloat16, "geometry " + key)
        flags.append(((a.view(t.int16) == b.view(t.int16)) & t.isfinite(a)).all())
    return [name for name, ok in zip(fields, t.stack(flags).tolist()) if not ok]


def test_frame(t, dist, d, stream, norm):
    n = len(d["x"])
    k = ((n + 23) // 24) * 12
    device = d["x"].device
    order = tw_stream.indices(t, device, n, k)
    result = dict(cut=k, trace={}, memory={}, samples=[])

    def ar(y):
        dist.all_reduce(y)
        return y

    def preserve(y):
        return ar(y.clone())

    def accept(ok):
        flag = t.tensor([int(ok)], dtype=t.int32, device=device)
        return int(ar(flag).item()) == 4

    def call(arm, trace=False, checkpoint=None):
        split = arm in ("weave", "weave_blocks")
        chunk = arm in ("blocks", "weave_blocks")
        args = (t, d, preserve if trace else ar, norm,
                order if split else None, k if split else None,
                stream if split else None, trace)
        if not chunk and checkpoint is None:
            return tw_stream.compute(*args)  # Original code for both timed controls.
        return ffn_flow.compute(*args, cap=CAP if chunk else None, checkpoint=checkpoint)

    # Reference is always the 11 captured service tensors, never another arm.
    for arm in ARMS:
        bad = failed(t, call(arm, trace=True), d, tw_stream.FIELDS)
        result["trace"][arm] = bad
        if not accept(not bad):
            return result
    for i in range(WARM + PAIRS):
        row = dict(order=sequence(i), values={})
        for arm in row["order"]:
            dist.barrier()
            t.npu.synchronize()
            t.npu.reset_peak_memory_stats()
            base = t.npu.memory_allocated()
            start = t.npu.Event(enable_timing=True)
            end = t.npu.Event(enable_timing=True)
            start.record()
            out = call(arm)
            end.record()
            end.synchronize()
            peak = t.npu.max_memory_allocated() - base
            ms = start.elapsed_time(end)
            bad = failed(t, out, d, OUTPUTS)
            del out
            row["values"][arm] = dict(ms=ms, base=base, peak=peak, failed=bad)
            if not accept(not bad):
                result["samples"].append(row)
                return result
        result["samples"].append(row)
    # This additional pass records an intermediate allocator watermark. No
    # allocator interrogation inside the timed interval above.
    for arm in ARMS:
        dist.barrier()
        t.npu.synchronize()
        t.npu.reset_peak_memory_stats()
        base = t.npu.memory_allocated()
        checkpoints = []
        out = call(arm, checkpoint=lambda: checkpoints.append(t.npu.max_memory_allocated() - base))
        t.npu.synchronize()
        peak = t.npu.max_memory_allocated() - base
        bad = failed(t, out, d, OUTPUTS)
        del out
        result["memory"][arm] = dict(base=base, through_ffn=checkpoints[0], peak=peak, failed=bad)
        if not accept(not bad):
            return result
    result["complete"] = True
    return result


def run(root, out, pin):
    rank = int(os.environ["RANK"])
    check(0 <= rank < 4 and os.environ["WORLD_SIZE"] == os.environ["LOCAL_WORLD_SIZE"] == "4"
          and int(os.environ["LOCAL_RANK"]) == rank and os.environ.get("TORCHELASTIC_RESTART_COUNT") == "0"
          and os.getenv("HCCL_DETERMINISTIC") == "true"
          and os.getenv("ASCEND_RT_VISIBLE_DEVICES") == "0,1,2,3", "TP4 owner scope")
    tw_inputs.private(out)
    check(not (out / f"rank-{rank}.json").exists(), "old receipt")
    cfg, frames = plan(root, rank)
    check(cfg["pin"] == pin, "source or input changed after CPU plan")
    for name in tw_capture.ENV:
        value = frames[0]["env"][name]
        check(all(f["env"][name] == value for f in frames), "inconsistent capture environment")
        if name not in ("HCCL_DETERMINISTIC", "ASCEND_RT_VISIBLE_DEVICES"):
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        check(os.getenv(name) == value, "replay environment " + name)
    check(version("torch-npu") == "2.10.0.post7", "runtime version")
    import torch
    import torch_npu  # noqa: F401
    from torch import distributed as dist
    from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op
    bootstrap_custom_op_env()
    torch.npu.set_device(rank)
    physical = tw_capture.physical(rank)
    check(physical == rank + 2, "wrong physical mapping")
    enable_custom_op()

    def norm(y, r, w):
        u, _, v = torch.ops._C_ascend.npu_add_rms_norm_bias(y, r, w, None, 1e-6)
        return u, v

    record = dict(config=cfg, rank=rank, physical=physical, frames=[])
    dist.init_process_group("hccl", init_method="env://", timeout=timedelta(seconds=150))
    try:
        extra = torch.npu.Stream()
        with torch.inference_mode():
            for f in frames:
                d = tw_inputs.load(root, rank, f["step"], f["metadata"][rank])
                result = test_frame(torch, dist, d, extra, norm)
                del d
                result.update(step=f["step"], rows=f["rows"], layer=f["layer"])
                record["frames"].append(result)
                print("frame", rank, f["step"], result["trace"], len(result["samples"]), flush=True)
                if not result.get("complete"):
                    break
    finally:
        dist.destroy_process_group()
    with (out / f"rank-{rank}.json").open("x") as fp:
        print(json.dumps(record, sort_keys=True, allow_nan=False), file=fp)
    # All ranks stop together after persisting numerical failures.
    check(all(f.get("complete") for f in record["frames"]), "numerical gate rejected")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--pin")
    a = p.parse_args()
    if a.out is None and a.pin is None:
        print(json.dumps(plan(a.candidate)[0], sort_keys=True))
    else:
        check(a.out is not None and a.pin is not None, "both --out and --pin required")
        run(a.candidate, a.out, a.pin)

"""Scheduler-only layer-3 BF16 K/V projection probe, no checkpoint code or full-model load."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import uuid


PREFIX = "model.language_model.layers.3.self_attn."
SEED = 1739
REPEATS = 8
WARMUP = 3


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _json_file(path):
    _require(path.is_file() and 0 < path.stat().st_size <= 64 << 20, "invalid metadata")
    data = path.read_bytes()
    return json.loads(data), _sha(data)


def _weights(torch, folder):
    root = Path(folder)
    cfg, config_id = _json_file(root / "config.json")
    index, index_id = _json_file(root / "model.safetensors.index.json")
    text = cfg.get("text_config", cfg)
    hidden = text["hidden_size"]
    _require(type(hidden) is int and hidden == 5120, "unexpected hidden size")
    _require(text["layer_types"][3] == "full_attention", "unexpected layer")
    width = text["num_key_value_heads"] * text["head_dim"]
    _require(type(width) is int and 0 < width <= hidden, "unexpected output width")
    tensors, ids = [], {}
    for kind in ("k_proj", "v_proj"):
        key = PREFIX + kind + ".weight"
        name = index["weight_map"][key]
        _require(re.fullmatch(r"[a-zA-Z0-9._-]+\.safetensors", name), "invalid shard name")
        with (root / name).open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            _require(0 < length <= 64 << 20, "invalid header")
            meta = json.loads(f.read(length))[key]
            _require(meta["dtype"] == "BF16" and meta["shape"] == [width, hidden],
                     "unexpected checkpoint dtype or shape")
            a, b = meta["data_offsets"]
            _require(type(a) is int and type(b) is int and a >= 0 and
                     b-a == width*hidden*2 and 8+length+b <= os.fstat(f.fileno()).st_size,
                     "invalid tensor offsets")
            f.seek(8+length+a)
            raw = bytearray(b-a)
            _require(f.readinto(raw) == len(raw), "short tensor")
        ids[kind] = _sha(raw)
        tensors.append(torch.frombuffer(raw, dtype=torch.bfloat16).reshape(width, hidden))
    weight = torch.cat(tensors, dim=0)
    _require(torch.isfinite(weight).all().item(), "non-finite checkpoint")
    return weight, dict(config_sha256=config_id, index_sha256=index_id,
                        weight_sha256=ids, weight_shape=list(weight.shape))


def _mapping(env):
    data, digest = _json_file(Path(env["QWEN_RUN_EVIDENCE"]) / "physical-mapping.json")
    physical = data["physical"]
    _require(type(physical) is int and physical in (2, 3, 4, 5)
             and data["logical"] == 0 and data["visible_count"] == 1
             and env.get("ASCEND_RT_VISIBLE_DEVICES") == str(physical-2),
             "unexpected scheduler mapping")
    return dict(logical=0, physical=physical, visible_count=1, mapping_sha256=digest,
                ASCEND_RT_VISIBLE_DEVICES=env["ASCEND_RT_VISIBLE_DEVICES"])


def _pid_proof(table, physical, pids):
    _require(re.search(rf"(?m)^\s*\|\s*{physical}\s+(?:Ascend\s*)?910B4\s*\|", table),
             "device identity mismatch")
    for entry in re.finditer(r"(?m)^\s*\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|", table):
        card, chip, pid = map(int, entry.groups())
        if card == physical and pid in pids:
            return dict(pid=pid, chip=chip, card=card, soc="910B4")
    raise ValueError("missing physical process proof")


def _project(torch, x, weight, rows):
    linear = torch.nn.functional.linear
    if rows == 64:
        return linear(x, weight)
    return torch.cat([linear(chunk, weight) for chunk in x.split(rows, dim=0)], dim=0)


def _compare(torch, expected, actual):
    if not torch.isfinite(expected).all().item() or not torch.isfinite(actual).all().item():
        raise ValueError("nonfinite projection")
    return (torch.equal(expected.view(torch.int16), actual.view(torch.int16)),
            float((actual.float()-expected.float()).abs().max().item()))


def _queue(torch, x, weight, barriers, synchronize):
    """Same 64 independent 64-row calls. The outer timing fence is the last barrier."""
    outputs = []
    interval = 64 // barriers
    for i, block in enumerate(x):
        outputs.append(torch.nn.functional.linear(block, weight))
        if (i+1) % interval == 0 and i+1 < 64:
            synchronize()
    return torch.stack(outputs)


def _measure(torch, weight, rows, synchronize, sync_only=False):
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    results = {str(r): dict(timing_ms=[], correctness=True, max_abs=0.0) for r in rows}
    orders = []
    for i in range(-WARMUP, REPEATS):
        shape = (64, 64, weight.shape[1]) if sync_only else (64, weight.shape[1])
        x = torch.randn(shape, generator=rng, dtype=torch.float32)
        x = x.to(dtype=torch.bfloat16).to(weight.device)
        if sync_only:
            x = x.unbind(0)
        order = rows if i % 2 == 0 else rows[::-1]
        outputs = {}
        for r in order:
            synchronize()
            start = time.perf_counter_ns()
            out = _queue(torch, x, weight, r, synchronize) if sync_only else _project(torch, x, weight, r)
            synchronize()
            ms = (time.perf_counter_ns()-start)/1e6
            outputs[r] = out
            if i >= 0:
                results[str(r)]["timing_ms"].append(ms)
        # Transfer outside timing, then compare even warmup outputs byte for byte.
        ref = outputs[64].cpu().contiguous()
        for r in rows:
            ok, error = _compare(torch, ref, outputs[r].cpu().contiguous())
            item = results[str(r)]
            item["correctness"] &= ok
            item["max_abs"] = max(item["max_abs"], error)
        if i >= 0:
            orders.append(order)
    for item in results.values():
        median = statistics.median(item["timing_ms"])
        _require(math.isfinite(median) and median > 0, "invalid timing")
        item.update(projected_rows_per_second=(4096000 if sync_only else 64000)/median, median_ms=median,
                    decision="screen_only" if item["correctness"] else "rejected")
    return results, orders


def run(model, rows, plan_sha256, run_id=None, sync_only=True):
    start = time.time_ns()
    run_id = run_id or uuid.uuid4().hex
    _require(re.fullmatch(r"[a-zA-Z0-9_-]{1,96}", run_id), "invalid run id")
    _require(re.fullmatch("[0-9a-f]{64}", plan_sha256), "invalid plan digest")
    _require(len(set(rows)) == len(rows) and all(type(r) is int and r in
             (1, 2, 4, 8, 16, 32, 64) for r in rows), "invalid rows")
    rows = [64] + [r for r in rows if r != 64]
    env = _mapping(os.environ)
    import torch
    import torch_npu
    _require(torch.npu.is_available() and torch.npu.device_count() == 1, "NPU not isolated")
    torch.npu.set_device(0)
    _require(torch.npu.current_device() == 0, "unexpected logical device")
    name = torch.npu.get_device_name(0)
    env.update(torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
               python=sys.version.split()[0], device_name=name, pid=os.getpid())
    with torch.inference_mode():
        weight, ids = _weights(torch, model)
        weight = weight.to("npu:0")
        torch.npu.synchronize()
        pids = {os.getpid()}
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("NSpid:"):
                pids.update(int(p) for p in line.split()[1:])
        table = subprocess.run(["npu-smi", "info"], capture_output=True, check=True,
                               timeout=15, text=True).stdout
        env["npu_smi"] = _pid_proof(table, env["physical"], pids)
        results, orders = _measure(torch, weight, rows, torch.npu.synchronize, sync_only)
    return dict(schema="switch-projection/v2", knob="barriers" if sync_only else "rows", source_sha256=_sha(
        Path(__file__).read_bytes().replace(b"\r\n", b"\n")), run_id=run_id,
        plan_sha256=plan_sha256, start_ns=start, end_ns=time.time_ns(),
        environment=env, results=results, orders=orders, seed=SEED, warmup=WARMUP,
        repeats=REPEATS, scope="layer3_kv_projection_synthetic_inputs_only", **ids)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True)
    cli.add_argument("--rows", nargs="+", type=int, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--run-id")
    # Native runtime imports can print banners. Reserve stdout for one JSON line.
    output = os.dup(1)
    with open(os.devnull, "w") as null:
        os.dup2(null.fileno(), 1)
    status = 0
    try:
        payload = run(**vars(cli.parse_args()))
    except Exception as exc:
        payload = {"status": "failed", "error": type(exc).__name__}
        if type(exc) is ValueError and exc.__traceback__:
            frame = exc.__traceback__
            while frame.tb_next:
                frame = frame.tb_next
            if frame.tb_frame.f_code in (_require.__code__, _pid_proof.__code__):
                payload["reason"] = str(exc)
        status = 1
    with os.fdopen(output, "w") as stream:
        print(json.dumps(payload, allow_nan=False, separators=(",", ":")), file=stream)
    sys.exit(status)

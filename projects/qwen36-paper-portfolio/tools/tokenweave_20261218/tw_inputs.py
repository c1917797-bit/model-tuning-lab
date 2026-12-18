"""Verify the frozen mixed-frame chain on CPU, then load one rank locally on NPU."""
import argparse
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re

from audit_tw import check, identity, iterations, read, sha

HERE = Path(__file__).resolve().parent
PLUGIN = "q38_tw_frames"
LAYERS = {17: 3, 35: 2, 48: 19, 55: 14}
SHARED = ("res", "w1", "w2", "ar1", "norm1", "res1", "ar2", "norm2", "res2")
PROMPT = "d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99"


def shapes(n, layer):
    # The next layer is full attention after 2 and 14, linear attention after 3 and 19.
    q = 3584 if (layer + 1) % 4 == 3 else 4096
    result = dict(x=[n, 1536], wo=[5120, 1536], w1=[5120], w2=[5120],
                  wup=[8704, 5120], wd=[5120, 4352], wq=[q, 5120],
                  up=[n, 8704], act=[n, 4352], q=[n, q])
    for key in ("o", "ar1", "ar2", "res", "norm1", "res1", "norm2", "res2", "down"):
        result[key] = [n, 5120]
    return result


def describe(meta, step, rank, server, source):
    _, p, context, d, generated = server
    n = context + generated
    pre = meta["pre"]
    check((meta["rank"], meta["logical"], meta["physical"]) == (rank, rank, rank+2)
          and meta["step"] == step and meta["source"] == source and meta["pid"] > 0
          and meta["env"]["HCCL_DETERMINISTIC"] == "true" and meta["graphs"]
          and not meta["errors"] and meta["layer"] == LAYERS[step], "frame identity")
    check(0 < n <= 8064 and len(pre) == len(set(pre)) == p and len(meta["q"]) == p+d
          and all(0 <= j < p+d for j in pre) and all(t > 0 for t in meta["q"])
          and len(meta["starts"]) == p+d and sum(meta["q"]) == n
          and sum(meta["q"][j] for j in pre) == context, "server shape")
    check(meta["reductions"] in (128, 129) and re.fullmatch(r"tp:\d+", meta["tp"]), "TP identity")
    items = meta["tensors"]
    expected = shapes(n, meta["layer"])
    check(set(items) == set(expected), "missing or extra tensor")
    for key, shape in expected.items():
        t = items[key]
        check(t["shape"] == shape and type(t["fmt"]) is int and
              re.fullmatch("[0-9a-f]{64}", t["sha256"]), "tensor description " + key)
    return (meta["layer"], meta["tp"], meta["reductions"], meta["q"], pre, meta["starts"],
            meta["env"], [items[k]["sha256"] for k in SHARED], {k: v["fmt"] for k,v in items.items()})


def private(folder):
    check(not folder.is_symlink() and folder.is_dir() and folder.stat().st_mode & 0o077 == 0,
          "private directory")


def raw(folder, step, key, info):
    file = folder / f"{step}-{key}.bin"
    check(not file.is_symlink() and file.is_file() and file.stat().st_mode & 0o777 == 0o600
          and file.stat().st_size == 2*prod(info["shape"]), f"RAW geometry or permission {step} {key}")
    return file


def plan(root, hash_rank=None):
    """The CPU plan hashes all files. Workers may instead hash their own rank."""
    root = Path(root)
    base = root / PLUGIN
    private(base)
    check(hash_rank is None or hash_rank in range(4), "rank")
    entry = read(root / "ENTRY_PLAN.json")
    pins = {k: sha(HERE/k) for k in ("tw_frames.py", "tw_capture.py")}
    cmd = entry["argv"]
    cfg = json.loads(cmd[cmd.index("--compilation-config")+1])
    check(entry["arm"] == "B" and entry["formal_comparison"] is False
          and entry["simultaneous"] is True and entry["plugin_hashes"] == pins
          and all(sha(root/"site"/k) == h for k,h in pins.items())
          and [p["key"] for p in entry["spec"]["plugins"]] == [PLUGIN]
          and entry["spec"]["plugins"][0]["module"] == "tw_frames"
          and Path(entry["plugin_env"]["Q38_TW_DIR"]).resolve() == base.resolve()
          and entry["pins"]["prompts"] == PROMPT and cfg["mode"] == 3
          and cfg["cudagraph_mode"] == "FULL_DECODE_ONLY" and cfg["pass_config"]["enable_sp"] is False
          and "--enforce-eager" not in cmd and "--enable-prefix-caching" in cmd
          and cmd[cmd.index("--tensor-parallel-size")+1] == "4"
          and cmd[cmd.index("--dtype")+1] == "bfloat16"
          and cmd[cmd.index("--max-num-batched-tokens")+1] == "8064"
          and json.loads(cmd[cmd.index("--speculative-config")+1])
          == {"method": "qwen3_5_mtp", "num_speculative_tokens": 1}, "wrong stack or plugin")
    check(read(root.parent/"exit_code") == 0 and read(root/"cleanup.json")["server_exit"] == 0,
          "service active or failed")
    logs = [root/f"server.{k}" for k in ("stdout", "stderr")]
    mixed = iterations("\n".join(f.read_text(errors="replace") for f in logs))
    check(len(mixed) >= max(LAYERS), "insufficient mixed frames")
    result = dict(source=pins, stage=sha(root/"ENTRY_PLAN.json"), server=[sha(f) for f in logs],
                  mixed_steps=len(mixed), diagnostic_only=True, frames=[])
    workers = {}
    for step, layer in LAYERS.items():
        ref, digests = None, []
        for rank in range(4):
            path = base / f"rank-{rank}"
            private(path)
            file = path / f"{step}.json"
            check(not file.is_symlink(), "manifest link")
            data = file.read_bytes()
            meta = json.loads(data)
            digests.append(sha256(data).hexdigest())
            desc = describe(meta, step, rank, mixed[step-1], pins["tw_frames.py"])
            check(ref is None or ref == desc, f"geometry or shared outputs differ {step} rank {rank}")
            ref = desc
            check(workers.setdefault(rank, meta["pid"]) == meta["pid"], "worker replaced")
            for key, info in meta["tensors"].items():
                file = raw(path, step, key, info)
                if hash_rank is None or hash_rank == rank:
                    check(sha(file) == info["sha256"], f"RAW digest mismatch {step} {rank} {key}")
        check(len(set(workers.values())) == 4, "duplicated worker")
        result["frames"].append(dict(step=step, rows=sum(meta["q"]), layer=layer,
                                     env=meta["env"], metadata=digests, native_agrees=True))
    result["plan_sha"] = identity(result)
    return result


def load(root, rank, step, metadata_sha=None):
    """Recheck bytes before transfer. Restore live NZ storage for matrix weights."""
    import numpy as np
    import torch
    import torch_npu
    from tw_capture import physical
    check(step in LAYERS and rank in range(4) and torch.npu.current_device() == rank
          and physical(rank) == rank+2, "wrong local device")
    if metadata_sha is None:
        frames = plan(root, rank)["frames"]
        metadata_sha = next(f["metadata"][rank] for f in frames if f["step"] == step)
    folder = Path(root)/PLUGIN/f"rank-{rank}"
    private(folder)
    data = (folder/f"{step}.json").read_bytes()
    check(sha256(data).hexdigest() == metadata_sha, "plan changed")
    meta = json.loads(data)
    check((meta["step"], meta["rank"]) == (step, rank), "wrong input")
    result = {}
    for key, shape in shapes(sum(meta["q"]), LAYERS[step]).items():
        info = meta["tensors"][key]
        check(info["shape"] == shape, "shape drift")
        buf = np.fromfile(raw(folder,step,key,info), dtype=np.int16)
        check(sha256(buf).hexdigest() == info["sha256"], "changed input " + key)
        value = torch.from_numpy(buf.reshape(shape)).view(torch.bfloat16).to(f"npu:{rank}")
        if key in ("wo", "wup", "wd", "wq") and info["fmt"] == 29:
            value = torch_npu.npu_format_cast(value, 29)
            check(int(torch_npu.get_npu_format(value)) == 29, "NZ not restored")
        result[key] = value
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    print(json.dumps(plan(p.parse_args().candidate), sort_keys=True))

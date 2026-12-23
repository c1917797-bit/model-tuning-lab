"""One private S102 speculative GDN call, no serving or timing credit.

Recreate the recorded physical slot numbers and padded stride. Replay twice,
then clear one input slot per trial. Never copy a complete hybrid cache, write
an S102 owner, or infer the A row hashes from its whole-layer digest.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite, prod
import os
from pathlib import Path
import re
import sys


INPUT = ("q", "k", "v", "g", "beta", "actual_seq_lengths",
         "ssm_state_indices", "num_accepted_tokens")
FILES = INPUT + ("pre", "post", "out")
DTYPES = {"torch.bfloat16": 2, "torch.float32": 4, "torch.int32": 4, "torch.int64": 8}
CELL = (12, 128, 128)
SLOT = prod(CELL)*4
OUT = 12*128*2
STACK = {"torch_npu": "2.10.0.post7", "vllm": "0.30.0+empty", "vllm-ascend": "0.30.0"}


def need(ok, what):
    if not ok:
        raise ValueError("S105 " + what)


def pin(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) is not None


def ints(seq, lo=1):
    return type(seq) is list and all(type(v) is int and v >= lo for v in seq)


def unique(items):
    d = dict(items)
    need(len(d) == len(items), "duplicate JSON field")
    return d


def read(path, size, digest):
    need(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size == size
         and (os.name != "posix" or path.stat().st_uid == os.getuid()), "capture file " + path.name)
    data = path.read_bytes()
    need(len(data) == size and sha256(data).hexdigest() == digest, "capture SHA " + path.name)
    return data


def storage(shape, stride):
    need(ints(shape) and ints(stride, 0) and 1 <= len(shape) == len(stride) <= 4, "layout")
    extent = 1
    for s, n in sorted(zip(stride, shape)):
        if n > 1:
            need(s >= extent, "overlapping tensor")
            extent += s*(n-1)
    return extent


def plan(meta, card, step, layer):
    slots, acc = meta["slots"], meta["accepted"]
    need(type(card) is int and 2 <= card <= 5 and step > 0 and 0 <= layer < 64 and layer % 4 != 3
         and all(type(meta[k]) is int and meta[k] == v for k, v in
                 (("rank", card-2), ("step", step), ("layer", layer))), "rank or frame")
    need(ints(acc) and 0 < len(acc) < 32 and max(acc) <= 2 and ints(slots)
         and len(set(slots)) == len(slots) == 2*len(acc), "physical slots or accepted depth")
    shape, stride = meta["cache_shape"], meta["cache_stride"]
    extent = storage(shape, stride)
    need(tuple(shape[1:]) == CELL and max(slots) < shape[0] and stride[1:] == [16384, 128, 1]
         and stride[0] >= prod(CELL), "FP32 cache layout")
    need(type(meta["scale"]) in (int, float) and isfinite(meta["scale"]) and meta["scale"] > 0
         and pin(meta["b_sha"]) and (meta["a_sha"] is None or pin(meta["a_sha"])), "scale or pins")
    return dict(physical=card, logical=0, rank=card-2, step=step, layer=layer,
                slots=slots, accepted=acc, cache_shape=shape, cache_stride=stride,
                cache_bytes=4*extent, scale=meta["scale"], a_sha=meta["a_sha"], b_sha=meta["b_sha"])


def load(t, owner, card, step, layer, digest):
    folder = owner/"Bobs"/f"slots102-r{card-2}"/f"s{step}-l{layer}"
    f = folder/"meta.json"
    need(pin(digest) and f.stat().st_size <= 1 << 20, "manifest")
    meta = json.loads(read(f, f.stat().st_size, digest), object_pairs_hook=unique)
    cfg = plan(meta, card, step, layer)
    cfg.update(meta_sha256=digest, owner=owner.name)
    d = len(cfg["accepted"])
    n = 2*d
    host = {}
    for key in FILES:
        info = meta["tensors"][key]
        name, shape = info["dtype"], info["shape"]
        need(name in DTYPES and pin(info["sha256"]) and
             storage(shape, info["stride"])*DTYPES[name] <= 128 << 20, "input layout " + key)
        raw = read(folder/(key+".bin"), prod(shape)*DTYPES[name], info["sha256"])
        x = t.frombuffer(bytearray(raw), dtype=getattr(t, name[6:])).reshape(shape)
        if key in INPUT[-3:]:
            need(x.dtype in (t.int32, t.int64), "integer input " + key)
        else:
            need(x.dtype in (t.bfloat16, t.float32), "floating input " + key)
            if key != "pre":  # An unused scratch slot may never have been initialized.
                need(bool(t.isfinite(x).all()), "nonfinite " + key)
        host[key] = x
    for k in ("q", "k", "v", "out"):
        x = host[k]
        need(x.dtype == t.bfloat16 and x.ndim == 3 and x.shape[0] == n and x.shape[2] == 128
             and 12 % x.shape[1] == 0, "BF16 " + k)
    need(host["q"].shape == host["k"].shape and
         tuple(host["v"].shape) == tuple(host["out"].shape) == (n, 12, 128) and
         all(tuple(host[k].shape) == (n, 12) for k in ("g", "beta")), "GDN geometry")
    pre, post = host["pre"], host["post"]
    need(pre.dtype == post.dtype == t.float32 and tuple(pre.shape) == (n, *CELL)
         and tuple(post.shape[1:]) == CELL and n < len(post) <= n+32-d
         and meta["tensors"]["post"]["sha256"] == cfg["b_sha"], "spec prefix plus prefill")
    lengths, ids, accepted = (host[key].reshape(-1).tolist() for key in INPUT[-3:])
    need(ids == cfg["slots"] and accepted == cfg["accepted"] and
         lengths in ([2]*d, [0]+[2]*d), "operator indices, accepted depth or lengths")
    selected = [2*i+a-1 for i, a in enumerate(accepted)]
    need(bool(t.isfinite(pre[selected]).all()), "nonfinite selected state")
    return cfg, meta["tensors"], host


def trials(acc):
    yield "original", None
    yield "repeat", None
    for i, a in enumerate(acc):
        yield "unused", 2*i+2-a
        yield "selected", 2*i+a-1


def raw(x):
    return memoryview(x.contiguous().numpy()).cast("B")


def observe(t, x, gold, first):
    # Compare every bit, including both signs of zero, in each logical row.
    need(x.shape == gold.shape == first.shape and x.dtype == gold.dtype == first.dtype
         and bool(t.isfinite(x).all()), "nonfinite replay or bad shape")
    def asbytes(z):
        return z.contiguous().view(t.uint8).reshape(len(x), -1)
    buf = asbytes(x)
    def changes(other):
        return t.count_nonzero(buf != asbytes(other), dim=1).tolist()
    return dict(rows=[sha256(raw(row)).hexdigest() for row in buf],
                recorded=changes(gold), original=changes(first))


def replay(t, op, cfg, specs, host, device):
    n = len(cfg["slots"])
    state = t.empty_strided(cfg["cache_shape"], cfg["cache_stride"], dtype=t.float32, device=device)
    need(list(state.stride()) == cfg["cache_stride"], "cache stride")
    args = {}
    for key in INPUT:
        x = host[key]
        y = t.empty_strided(x.shape, specs[key]["stride"], dtype=x.dtype, device=device)
        y.copy_(x)
        need(list(y.stride()) == specs[key]["stride"], "argument stride " + key)
        args[key] = y
    def check_inputs():
        for key, x in args.items():
            need(raw(x.cpu().contiguous().view(t.uint8)) == raw(host[key].view(t.uint8)),
                 "mutated input " + key)
    def gather():
        return t.stack([state[s] for s in cfg["slots"]]).to("cpu", copy=True).contiguous()
    check_inputs()
    controls = []
    tail = raw(host["post"][n:])
    for arm, clear in trials(cfg["accepted"]):
        # Keep fresh input bytes even if a previous trial overwrote both draft slots.
        pre = host["pre"].clone()
        if clear is not None:
            pre[clear].zero_()
        src = pre.to(device)
        for i, s in enumerate(cfg["slots"]):
            state[s].copy_(src[i])
        need(raw(gather()) == raw(pre), "physical restore")
        out = op(args["q"], args["k"], args["v"], state, g=args["g"], beta=args["beta"],
                 scale=cfg["scale"], actual_seq_lengths=args["actual_seq_lengths"],
                 ssm_state_indices=args["ssm_state_indices"], num_accepted_tokens=args["num_accepted_tokens"])
        need(out.device == state.device, "operator device")
        out = out.detach().to("cpu", copy=True).contiguous()
        post = gather()
        check_inputs()
        if arm == "original":
            ref_out, ref_post = out, post
        h = sha256(raw(post))
        h.update(tail)
        controls.append(dict(arm=arm, clear=clear, replaced_sha=h.hexdigest(),
                             out=observe(t, out, host["out"], ref_out),
                             post=observe(t, post, host["post"][:n], ref_post)))
    return dict(config=cfg, trials=controls, formal=False, model=False)


def hashes(t, host, n):
    def rows(x):
        return [sha256(raw(r.contiguous().view(t.uint8))).hexdigest() for r in x[:n]]
    return {k: rows(host[k]) for k in ("out", "post", "pre")}


def audit(report, cfg, recorded):
    rows = report["trials"]
    n = len(cfg["slots"])
    need(report["config"] == cfg and report["formal"] is False and report["model"] is False
         and len(rows) == 2+n, "config or incomplete trials")
    controls = []
    exact = []
    same = []
    for trial, (arm, clear) in zip(rows, trials(cfg["accepted"])):
        need(trial["arm"] == arm and trial["clear"] == clear and pin(trial["replaced_sha"]),
             "control order or digest")
        changed = {}
        matched = True
        for key, width in (("post", SLOT), ("out", OUT)):
            info = trial[key]
            need(len(info["rows"]) == n and all(pin(v) for v in info["rows"]), "row hashes")
            for label, other in (("recorded", recorded[key]), ("original", rows[0][key]["rows"])):
                count = info[label]
                need(ints(count, 0) and len(count) == n and max(count) <= width
                     and all((a == b) == (v == 0) for a, b, v in zip(info["rows"], other, count)),
                     "byte counts vs SHA")
            changed[key] = [i for i, v in enumerate(info["original"]) if v]
            matched &= not any(info["recorded"])
        b = trial["replaced_sha"] == cfg["b_sha"]
        need(b == (not any(trial["post"]["recorded"])), "B suffix splice")
        exact.append(matched)
        same.append(not any(changed.values()))
        row = dict(arm=arm, clear=clear, recorded=matched, same_as_first=same[-1],
                   replaced_matches_b=b, replaced_matches_a=None if cfg["a_sha"] is None
                   else trial["replaced_sha"] == cfg["a_sha"], changed_vs_first=changed)
        if clear is not None:
            pair = {clear//2*2, clear//2*2+1}
            active = recorded["pre"][clear] != ZERO
            local = all(set(ids).issubset(pair) for ids in changed.values())
            response = all(changed.values()) and local if arm == "selected" else same[-1]
            row.update(physical_slot=cfg["slots"][clear], perturbation=active,
                       local=local, expected_response=response, supported=active and response)
        controls.append(row)
    ok = exact[0] and exact[1] and same[1] and all(x["supported"] for x in controls[2:])
    return dict(rank=cfg["rank"], step=cfg["step"], layer=cfg["layer"], matched=exact[:2],
                repeat_exact=same[1], control_pass=ok, trials=controls, formal=False, model=False,
                numerical_gate_passed=False)


ZERO = sha256(bytes(SLOT)).hexdigest()


def source():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("run", "audit"))
    p.add_argument("card", type=int, choices=range(2, 6))
    p.add_argument("owner", type=Path)
    p.add_argument("step", type=int)
    p.add_argument("layer", type=int)
    p.add_argument("digest")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    import torch as t
    t.set_num_threads(2)
    cfg, specs, host = load(t, a.owner, a.card, a.step, a.layer, a.digest)
    cfg["source_sha256"] = source()
    records = hashes(t, host, len(cfg["slots"]))
    if a.mode == "audit":
        need(a.report is not None and not a.report.is_symlink(), "report")
        report = json.loads(a.report.read_bytes(), object_pairs_hook=unique)
        need(all(report["stack"][k] == v for k, v in STACK.items()) and
             pin(report["stack"]["gdn_sha256"]), "runtime binding")
        result = audit(report, cfg, records)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0 if result["control_pass"] else 2
    path = Path(os.environ["QWEN_RUN_EVIDENCE"])/"replay105.json"
    need(a.report is None and not path.exists() and path.parent.name.startswith("tw105-")
         and f".physical-{a.card}." in path.parent.name and path.parent.parent == a.owner.parent
         and os.environ["ASCEND_RT_VISIBLE_DEVICES"] == str(a.card-2), "MAIN owner")
    from tw_capture import physical
    import torch_npu  # registers the NPU backend
    from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op
    bootstrap_custom_op_env()
    t.npu.set_device(0)
    stack = {name: version(name) for name in ("torch", *STACK)}
    need(t.npu.device_count() == 1 and physical(0) == a.card
         and all(stack[k] == v for k, v in STACK.items()), "stack or card")
    enable_custom_op()
    from vllm_ascend.ops import gdn
    stack["gdn"] = str(Path(gdn.__file__).resolve())
    stack["gdn_sha256"] = sha256(Path(gdn.__file__).read_bytes()).hexdigest()
    need(cfg["cache_bytes"] < t.npu.mem_get_info()[0], "insufficient private cache")
    with t.inference_mode():
        report = replay(t, gdn.recurrent_gated_delta_rule, cfg, specs, host, "npu:0")
    need(physical(0) == a.card, "device changed")
    report.update(stack=stack)
    result = audit(report, cfg, records)
    with path.open("x", encoding="utf-8") as f:
        print(json.dumps(report, sort_keys=True, allow_nan=False), file=f)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0  # Relay separately distinguishes valid adverse evidence from execution failure.


if __name__ == "__main__":
    sys.exit(main())

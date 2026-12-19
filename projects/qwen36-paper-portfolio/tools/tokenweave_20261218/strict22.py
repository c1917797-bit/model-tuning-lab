"""Frozen four-frame BF16 all-reduce placement intervention, never a service benchmark.

CPU pin: python3 -B strict22.py C
After MAIN releases the separately launched true and strict processes, audit via
python3 -B strict22.py C OWNER/results. Exit 2 retains a failed diagnostic.
"""
import argparse
from base64 import b64decode, b64encode
from datetime import timedelta
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys

import row_probe as row
from row_probe import check, identity, read, runner, sha

HERE = Path(__file__).resolve().parent
ARMS = ("true", "strict")
EDGES = (("o", "ar1"), ("down", "ar2"))
KEY = "HCCL_DETERMINISTIC"
NPU = "2.10.0.post7"
MODES = row.MODES


def plan(root, rank=None):
    prev, frames = row.plan(root, rank)
    env = frames[0]["env"]
    check(env[KEY] == "true" and env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3"
          and all(f["env"] == env for f in frames), "expected native true capture")
    cfg = dict(sources={**prev["sources"], **{n: sha(HERE/n) for n in
                       ("strict22.py", "strict22.sh")}}, capture=prev["capture"],
               row_pin=prev["pin"], modes=list(MODES), arms=list(ARMS),
               edges=dict(EDGES), native_env=env, performance=False,
               torch_npu=NPU, full_model_attribution=False)
    cfg["pin"] = identity(cfg)
    return cfg, frames


def bf16_bits(t, x, n):
    import numpy as np
    check(x.dtype == t.bfloat16 and tuple(x.shape) == (n, 5120), "BF16 geometry")
    bits = x.contiguous().view(t.int16).cpu().numpy()
    check(not np.any((bits & 0x7f80) == 0x7f80), "nonfinite BF16")
    return bits


def delta(bits, ref):
    import numpy as np
    check(bits.shape == ref.shape and bits.dtype == ref.dtype == np.int16, "bit geometry")
    mask = bits != ref
    changed = np.flatnonzero(mask.any(axis=1))
    first = int(changed[0]) if len(changed) else None
    col = int(np.flatnonzero(mask[first])[0]) if first is not None else None
    return dict(rows=len(changed), first_row=first, first_col=col)


def sample(bits, ref, own, mode):
    # Whole matrices are compared bitwise in each worker. Private per-row SHA256
    # chains are sufficient for cross-process comparisons with no new RAW files.
    buf = b"".join(sha256(line).digest() for line in bits)
    return dict(mode=mode, digest=sha256(bits).hexdigest(),
                rows_b64=b64encode(buf).decode("ascii"),
                vs_capture=delta(bits, ref), vs_identity=delta(bits, own))


def probe(t, dist, d, n):
    import numpy as np
    result = {}
    for src, dst in EDGES:
        ref = bf16_bits(t, d[dst], n)
        source = bf16_bits(t, d[src], n)
        edge = dict(input_sha=sha256(source).hexdigest(),
                    captured_sha=sha256(ref).hexdigest(), samples=[])
        result[dst] = edge
        own = None
        for mode in MODES:
            order = row.rows(n, mode)
            index = t.tensor(order, dtype=t.long, device=d[src].device)
            # All ranks send identical permutations of their independent inputs.
            # Down is never recomputed from, or fed by, the first reduction.
            x = t.index_select(d[src], 0, index)
            dist.all_reduce(x)
            restored = np.empty_like(ref)
            restored[order] = bf16_bits(t, x, n)
            if mode == "identity":
                own = restored
            edge["samples"].append(sample(restored, ref, own, mode))
        check(sha256(bf16_bits(t, d[src], n)).hexdigest() == edge["input_sha"],
              "source overwritten")
    return result


def run(root, out, pin, arm):
    rank = int(os.environ["RANK"])
    check(arm in ARMS and out.name == arm and 0 <= rank < 4
          and os.environ["WORLD_SIZE"] == os.environ["LOCAL_WORLD_SIZE"] == "4"
          and int(os.environ["LOCAL_RANK"]) == rank
          and os.getenv("TORCHELASTIC_RESTART_COUNT") == "0"
          and os.getenv(KEY) == arm and os.getenv("ASCEND_RT_VISIBLE_DEVICES") == "0,1,2,3",
          "TP4 owner scope or arm")
    runner.tw_inputs.private(out)
    receipt = out/f"rank-{rank}.json"
    check(not receipt.exists(), "stale output")
    cfg, frames = plan(root, rank)
    check(cfg["pin"] == pin, "source or input changed after CPU plan")
    expected = {**cfg["native_env"], KEY: arm}
    for key in runner.tw_capture.ENV:
        if key not in (KEY, "ASCEND_RT_VISIBLE_DEVICES"):
            if expected[key] is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = expected[key]
    check(version("torch-npu") == NPU, "unvalidated runtime")
    import torch
    import torch_npu  # noqa: F401
    from torch import distributed as dist
    torch.npu.set_device(rank)
    physical = runner.tw_capture.physical(rank)
    check(physical == rank + 2, "wrong physical mapping")
    record = dict(config=cfg, arm=arm, rank=rank, physical=physical, pid=os.getpid(),
                  torch_version=str(torch.__version__), frames=[])
    dist.init_process_group("hccl", init_method="env://", timeout=timedelta(seconds=150))
    try:
        check(dist.get_world_size() == 4 and dist.get_rank() == rank
              and dist.get_backend() == "hccl", "HCCL topology")
        record["env"] = {k: os.getenv(k) for k in runner.tw_capture.ENV}
        check(record["env"] == expected, "replay environment")
        with torch.inference_mode():
            for f in frames:
                d = runner.tw_inputs.load(root, rank, f["step"], f["metadata"][rank])
                edges = probe(torch, dist, d, f["rows"])
                del d
                record["frames"].append(dict(step=f["step"], layer=f["layer"],
                                             n=f["rows"], edges=edges))
                print("frame", arm, rank, f["step"], flush=True)
        check({k: os.getenv(k) for k in runner.tw_capture.ENV} == expected,
              "replay environment changed")
    finally:
        dist.destroy_process_group()
    with receipt.open("x") as fp:
        json.dump(record, fp, allow_nan=False, sort_keys=True)


def row_hashes(sample, n):
    raw = b64decode(sample["rows_b64"], validate=True)
    check(len(raw) == n*32, "row hash coverage")
    return [raw[i:i+32] for i in range(0, len(raw), 32)]


def compare_rows(left, right):
    check(len(left) == len(right), "row digest coverage")
    changed = [i for i, (a, b) in enumerate(zip(left, right)) if a != b]
    return dict(rows=len(changed), first_row=changed[0] if changed else None)


def verify_delta(value, n, equal, expected=None):
    k, i, j = (value[x] for x in ("rows", "first_row", "first_col"))
    check(type(k) is int and 0 <= k <= n and (k == 0) == equal, "counter or digest")
    if k:
        check(type(i) is type(j) is int and 0 <= i <= n-k and 0 <= j < 5120, "first bit")
    else:
        check(i is j is None, "unexpected mismatch coordinates")
    if expected is not None:
        check(k == expected["rows"] and i == expected["first_row"], "row digest mismatch")


def compare_edge(a, b, n):
    check(a["captured_sha"] == b["captured_sha"], "native reference changed")
    hashes = {}
    for arm, edge in zip(ARMS, (a, b)):
        check([x["mode"] for x in edge["samples"]] == list(MODES), "placement coverage")
        hashes[arm] = [row_hashes(x, n) for x in edge["samples"]]
    result = {}
    for j, mode in enumerate(MODES):
        stats = {}
        for arm, edge in zip(ARMS, (a, b)):
            s = edge["samples"][j]
            check(re.fullmatch("[0-9a-f]{64}", s["digest"]), "output hash")
            capture = None
            if a["samples"][0]["digest"] == a["captured_sha"]:
                capture = compare_rows(hashes[arm][j], hashes["true"][0])
            verify_delta(s["vs_capture"], n, s["digest"] == edge["captured_sha"], capture)
            verify_delta(s["vs_identity"], n, s["digest"] == edge["samples"][0]["digest"],
                         compare_rows(hashes[arm][j], hashes[arm][0]))
            stats[arm+"_vs_capture"] = s["vs_capture"]
            stats[arm+"_vs_identity"] = s["vs_identity"]
        cross = compare_rows(hashes["true"][j], hashes["strict"][j])
        check((cross["rows"] == 0) == (a["samples"][j]["digest"] == b["samples"][j]["digest"]),
              "cross-arm digest mismatch")
        stats["strict_vs_true_same_placement"] = cross
        result[mode] = stats
    return result


def summarize(frames):
    gates = {key: None for key in ("true_identity_vs_capture", "strict_identity_vs_capture",
                                   "strict_vs_identity", "strict_vs_capture",
                                   "strict_vs_true_same_placement")}
    observed = {}
    for f in frames:
        for edge, placements in f["edges"].items():
            for mode, stats in placements.items():
                for label, value in stats.items():
                    if not value["rows"]:
                        continue
                    event = dict(step=f["step"], layer=f["layer"], edge=edge, mode=mode, **value)
                    observed.setdefault(label, event)
                    if label in gates and gates[label] is None:
                        gates[label] = event
                    if mode == "identity" and label in ("true_vs_capture", "strict_vs_capture"):
                        key = label.replace("_vs_", "_identity_vs_")
                        if gates[key] is None:
                            gates[key] = event
    failure = next((name for name, diff in gates.items() if diff is not None), None)
    return dict(passed=failure is None, failure=failure, first_differences=observed,
                first_failed_gate=gates.get(failure), gates={k:v is None for k,v in gates.items()},
                coordinate_system="zero-based logical row, column after restoring placement",
                frame_edges=len(frames)*len(EDGES), comparisons_per_arm=len(frames)*len(EDGES)*len(MODES),
                denominator_rows_per_mode=sum(f["n"] for f in frames)*len(EDGES),
                frames=frames, strict_activation_independently_proven=False,
                performance=False, full_model_attribution=False)


def assess(cfg, reports, refs=None):
    pids, versions = set(), set()
    for arm in ARMS:
        check(len(reports[arm]) == 4, "incomplete TP4")
        for i, r in enumerate(reports[arm]):
            check(r["config"] == cfg and (r["rank"], r["physical"], r["arm"]) == (i, i+2, arm)
                  and r["env"] == {**cfg["native_env"], KEY: arm}
                  and r["pid"] > 0 and len(r["frames"]) == len(runner.FRAMES), "rank or source mismatch")
            pids.add(r["pid"])
            versions.add(r["torch_version"])
    check(len(versions) == 1 and len(pids) == 8, "torch build or duplicated process")
    results = []
    for z, (step, layer, n) in enumerate(runner.FRAMES):
        frame = dict(step=step, layer=layer, n=n, edges={})
        for src, dst in EDGES:
            a, b = [reports[arm][0]["frames"][z]["edges"][dst] for arm in ARMS]
            for i in range(4):
                aa, bb = [reports[arm][i]["frames"][z] for arm in ARMS]
                for f, canonical in ((aa, a), (bb, b)):
                    check((f["step"], f["layer"], f["n"]) == (step, layer, n)
                          and set(f["edges"]) == set(dict(EDGES).values()), "frame identity")
                    edge = f["edges"][dst]
                    check(edge["captured_sha"] == canonical["captured_sha"]
                          and edge["samples"] == canonical["samples"], "TP rank outputs differ")
                    if refs is not None:
                        ref = refs[z][i]
                        check((edge["input_sha"], edge["captured_sha"]) == (ref[src], ref[dst]),
                              "capture binding")
                check(aa["edges"][dst]["input_sha"] == bb["edges"][dst]["input_sha"],
                      "input differs across arms")
            frame["edges"][dst] = compare_edge(a, b, n)
        results.append(frame)
    return summarize(results)


def audit(root, out, pending=None):
    runner.tw_inputs.private(out)
    status = {}
    for arm in ARMS:
        code = out/(arm+".rc")
        log = out/(arm+".log")
        status[arm] = read(code) if code.is_file() else None
        if status[arm] != 0:
            return dict(passed=False, failure=arm+"_runtime_failed_or_unsupported",
                        status=status, log_sha256=sha(log) if log.is_file() else None,
                        performance=False, full_model_attribution=False)
        text = log.read_text(errors="replace")
        if re.search(r"(?im)(?:HCCL_DETERMINISTIC|\bstrict\b).{0,180}(?:not support|unsupported|invalid|ignor|fallback)"
                     r"|(?:not support|unsupported|invalid|ignor|fallback).{0,180}(?:HCCL_DETERMINISTIC|\bstrict\b)", text):
            return dict(passed=False, failure=arm+"_runtime_rejected_setting", status=status,
                        log_sha256=sha(log), performance=False, full_model_attribution=False)
    reports, stamps = {}, {}
    for arm in ARMS:
        folder = out/arm
        runner.tw_inputs.private(folder)
        files = [folder/f"rank-{i}.json" for i in range(4)]
        check(set(folder.iterdir()) == set(files)
              and all(not p.is_symlink() for p in files), "unexpected worker files")
        reports[arm] = [read(p) for p in files]
        stamps[arm] = [sha(p) for p in files]
    refs = None
    if pending:
        # MAIN still owns the cards. Workers have already re-hashed their inputs.
        cfg = reports["true"][0]["config"]
        check(cfg["pin"] == pending == identity({k:v for k,v in cfg.items() if k != "pin"}),
              "invalid owner pin")
    else:
        cfg, frames = plan(root)
        refs = []
        for f in frames:
            ref = []
            for i, stamp in enumerate(f["metadata"]):
                meta = root/runner.tw_inputs.PLUGIN/f"rank-{i}"/(str(f["step"])+".json")
                raw = meta.read_bytes()
                check(sha256(raw).hexdigest() == stamp, "metadata drift")
                ref.append({k:v["sha256"] for k,v in json.loads(raw)["tensors"].items()})
            refs.append(ref)
    report = assess(cfg, reports, refs)
    report.update(config=cfg, ranks_sha256=stamps)
    if not pending:
        check(read(out.parent/"exit_code") == (0 if report["passed"] else 2), "owner state")
        check(read(out/"verdict.json") == report, "owner verdict drift")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("results", type=Path, nargs="?")
    p.add_argument("--out", type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--pin")
    p.add_argument("--pending", action="store_true")
    a = p.parse_args()
    if a.out:
        check(a.arm and a.pin and not a.pending and not a.results, "invalid worker arguments")
        run(a.candidate, a.out, a.pin, a.arm)
        return 0
    check(not a.arm and bool(a.pin) == a.pending and (a.results or not a.pending), "invalid mode")
    if a.results:
        try:
            obj = audit(a.candidate, a.results, a.pin)
        except (RuntimeError, ValueError, AssertionError, OSError, TypeError, IndexError, KeyError) as e:
            print("audit rejected:", str(e), file=sys.stderr)
            obj = dict(passed=False, failure="invalid_or_incomplete_evidence",
                       performance=False, full_model_attribution=False)
    else:
        obj = plan(a.candidate)[0]
    print(json.dumps(obj, sort_keys=True, allow_nan=False))
    return 0 if obj.get("passed", True) else 2


if __name__ == "__main__":
    sys.exit(main())

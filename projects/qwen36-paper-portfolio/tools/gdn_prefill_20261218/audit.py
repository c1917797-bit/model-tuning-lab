"""Audit only the adapter receipts. No model acceptance or speed claim."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def require(value, message):
    if not value:
        raise ValueError(message)


def rank_data(root, rank, mode, plugin):
    path = root / f"gdn-prefill-{rank}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    require(rows and all(x["rank"] == rank for x in rows), "missing or mixed rank")
    init = rows.pop(0)
    require(init["event"] == "init" and init["mode"] == mode and init["plugin"] == plugin,
            "plugin identity/mode")
    stride = init["every"]
    require(type(stride) is int and stride >= 1, "invalid sample period")
    steps, pairs, timing = [], [], {False: [], True: []}
    mixed = 0
    for row in rows:
        number = len(steps) + 1
        require(row["step"] == number, "missing or repeated step")
        if row["event"] == "pair":
            require(mode == "verify" and all(row[name] is True for name in
                    ("ok","output_equal","state_equal","output_finite","state_finite")),
                    "failed verification or unrequested pair")
            require(row["output_dtype"] == "torch.bfloat16" and row["state_dtype"] == "torch.float32",
                    "unexpected result precision")
            require(all(math.isfinite(row[name]) and row[name] > 0
                        for name in ("native_ms", "candidate_ms")), "invalid events")
            pairs.append(row)
            continue
        require(row["event"] == "step" and row["returned"] is True, "incomplete step")
        require(row["calls"] == row["eligible"] == 48 and row["skips"] == {}, "incomplete FLA coverage")
        require(row["taken"] == (0 if mode == "observe" else 48), "takeover count")
        require(row["q"][1] == row["v"][1] and 1 < row["q"][1] <= row["scheduled"], "row count")
        offset = len(steps)*48
        expected = [i for i in range(1,49) if (offset+i-1) % stride == 0] if mode == "verify" else []
        require([pair["call"] for pair in pairs] == expected and row["checked"] == len(expected),
                "missing or duplicated verification")
        for pair in pairs:
            i = offset + pair["call"]
            require(pair["eligible_id"] == i and pair["rows"] == row["q"][1]
                    and pair["reverse"] == bool(((i-1)//stride) % 2), "pair identity")
            if row["spec"]:
                timing[pair["reverse"]].append(pair)
        mixed += int(row["spec"] > 0)
        pairs.clear()
        steps.append({k:v for k,v in row.items() if k != "rank"})
    require(not pairs and mixed, "unclosed step or no speculative mixed prefill")
    summary = dict(rank=rank, steps=len(steps), speculative_mixed=mixed, checked=sum(x["checked"] for x in steps),
                   taken=sum(x["taken"] for x in steps),
                   direct_views=sum(all(x["views"]) for x in steps), mixed_orders={})
    if mode == "verify":
        for reverse, samples in timing.items():
            require(samples, "missing mixed pairs in one order")
            delta = [p["native_ms"] - p["candidate_ms"] for p in samples]
            summary["mixed_orders"]["BA" if reverse else "AB"] = dict(
                samples=len(samples), median_saving_ms=median(delta), sum_saving_ms=sum(delta),
                native_ms=sum(p["native_ms"] for p in samples),
                candidate_ms=sum(p["candidate_ms"] for p in samples))
    return (init["native"], stride, steps), summary


def audit(root, mode, plugin):
    files = set(root.glob("gdn-prefill-*.jsonl"))
    require(files == {root/f"gdn-prefill-{i}.jsonl" for i in range(4)}, "require exactly TP4")
    data = [rank_data(root, rank, mode, plugin) for rank in range(4)]
    first = data[0][0]
    require(all(meta == first for meta, _ in data), "TP geometry, native or sampling drift")
    return dict(mode=mode, every=first[1], plugin=plugin, native=first[0],
                full_adapter_check=mode == "verify" and first[1] == 1,
                formal_comparison=False, ranks=[s for _,s in data])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mode", choices=["observe","verify","candidate"], default="verify")
    parser.add_argument("--plugin", type=Path, default=Path(__file__).with_name("gdn_prefill_probe.py"))
    args = parser.parse_args()
    sha = hashlib.sha256(args.plugin.read_bytes()).hexdigest()
    print(json.dumps(audit(args.root, args.mode, sha), indent=2))

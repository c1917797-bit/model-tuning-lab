"""Cross-check receiver identities against the unchanged split transformation verifier."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
AUDITOR = "deb5e786af5a32a063fcac648775b25e2f1b20cde702b4f77dbc3e67c747719a"
BOUND = "37d7611933f96df8cd3bd6593fef8c66b510ceba6a44c3484de1a85214fc6c2a"
LAYERS = [i for i in range(64) if i % 4 != 3]
KEY = "gdn_split_bound"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


need(digest(HERE/"audit_split.py") == AUDITOR, "wrong transformation auditor")
import audit_split as old
need(Path(old.__file__).resolve() == HERE/"audit_split.py", "auditor import drift")

PINS = {
    "gdn_split_probe.py": old.PLUGIN,
    "patch_qwen3_5.py": "d03acb92eb9f42070bb3097d4ec5536fdaa12e8fb7ab19932b83bda12bd45737",
    "qwen_gdn_linear_attn.py": "b80f8e6f3fff442fb880aebb3209c52f814f66490009f4ac4003de603576d10a",
    "forward_context.py": "cc1473477dcc7b762c3901b25cc7bf35c06a2c42f193136fed553abf6fe33f0e",
}


def number(n):
    return type(n) is int and n >= 0


def validated_binding(data, rank, init, steps):
    need(data.endswith(b"\n"), f"rank {rank}: interrupted binding trace")
    events = [old.read(line) for line in data.splitlines()]
    need(len(events) >= 3 and all(isinstance(e,dict) and number(e["rank"])
         and e["rank"] == rank for e in events), f"rank {rank}: expected identity and live bindings")
    start = events[0]
    need(number(start["pid"]) and number(start["every"]) and
         start == dict(init, native=PINS, sha=BOUND), f"rank {rank}: mismatched PID, mode or source")
    need(events[1] == dict(event="bound", rank=rank, layers=LAYERS,
                           receiver="QwenGatedDeltaNetAttention"), "unbound receiver")
    fields = {"event","step","layers","requests","scheduled","spec","rank"}
    live = events[2:]
    for row in events[1:]:
        need(type(row["layers"]) is list and all(number(i) for i in row["layers"])
             and sorted(row["layers"]) == LAYERS, "missing or repeated layer ID")
    for row in live:
        need(all(number(row[k]) for k in ("step", *old.GEOMETRY)), "invalid binding counts")
    if live[0]["event"] == "prefill":
        first = live.pop(0)
        need(set(first) == fields and first["spec"] == first["step"] == 0
             and 1 <= first["requests"] <= 32 and 2 < first["scheduled"] <= 8064, "prefill identity")
    need(len(live) == len(steps), "missing or extra mixed binding")
    for row, move in zip(live, steps):
        need(set(row) == fields | {"shape"} and row["event"] == "mixed"
             and all(row[k] == move[k] for k in ("step", *old.GEOMETRY)), "shape/step divergence")
        s,p,route = row["shape"]
        need(number(s) and number(p) and s >= row["spec"] and s <= 2*(row["requests"]-1)
             and p > 2 and s+p == row["scheduled"], "incorrect native partition lengths")
        need(route in ("contiguous","interleaved") and move[route] == 48, "wrong transformation route")
    return [{k:v for k,v in row.items() if k != "rank"} for row in events[1:]]


def deployment(root, mode, every):
    arm = root.parent
    plan = arm/"ENTRY_PLAN.json"
    if not plan.exists():
        return None
    data = old.read(plan.read_bytes())
    env = data["plugin_env"]
    active = env["VLLM_PLUGINS"].split(",")
    need(data["arm"] == "B" and data["formal_comparison"] is False
         and env["GDN_SPLIT_MODE"] == mode and env.get("GDN_SPLIT_EVERY","1") == str(every)
         and active.count(KEY) == 1 and "gdn_split_probe" not in active
         and Path(env["GDN_SPLIT_OUT"]).name == root.name == KEY, "deployment mismatch")
    for name,pin in (("gdn_split_bound.py",BOUND), ("gdn_split_probe.py",old.PLUGIN)):
        need(data["plugin_hashes"][name] == pin == digest(arm/"site"/name), "staged source drift")
    return digest(plan)


def audit(root, mode="verify", geometry=None, expected_steps=None):
    for stem, pattern in (("gdn-split","gdn-split-*.jsonl"), ("binding","binding-*.jsonl")):
        need({p.name for p in root.glob(pattern)} == {f"{stem}-{i}.jsonl" for i in range(4)},
             "require exactly four ranks for " + stem)
    hashes, pids = {}, []
    for rank in range(4):
        previous = root/f"gdn-split-{rank}.jsonl"
        init, steps, hashes[previous.name] = old.rank_trace(previous,rank,mode)
        pids.append(init["pid"])
        bound = root/f"binding-{rank}.jsonl"
        need(bound.is_file() and not bound.is_symlink(), "invalid binding trace")
        data = bound.read_bytes()
        hashes[bound.name] = sha256(data).hexdigest()
        events = validated_binding(data,rank,init,steps)
        if rank == 0:
            control = steps,events,init["every"]
        else:
            need(control == (steps,events,init["every"]), "mixed receipt mismatch across ranks")
    need(len(set(pids)) == 4, "duplicate worker PID")
    need(any(x["contiguous"] for x in steps), "merge only, no split coverage")
    if expected_steps is not None:
        need(expected_steps == len(steps), "external mixed count mismatch")
    if geometry is not None:
        need(geometry == [{k:r[k] for k in old.GEOMETRY} for r in steps]
             and all(number(v) for row in geometry for v in row.values()), "external mixed geometry mismatch")
    return dict(schema="gdn-split-bound-audit/v1", mode=mode, tp=4, worker_pids=pids,
                recorded_mixed_steps=len(steps), continuous_steps=sum(x["contiguous"]>0 for x in steps),
                interleaved_steps=sum(x["interleaved"]>0 for x in steps),
                unique_layers_per_step=len(LAYERS), full_recorded_transform_check=mode=="verify",
                per_rank={key:sum(x[key] for x in steps) for key in old.COUNTS},
                external_count_checked=expected_steps is not None or geometry is not None,
                external_geometry_checked=geometry is not None,
                plan_sha256=deployment(root,mode,init["every"]), plugin=BOUND, dependencies=PINS,
                native=old.NATIVE, traces=hashes, formal_comparison=False, model_correctness_checked=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--mode", choices=old.MODES, default="verify")
    parser.add_argument("--expected-steps", type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--expected-geometry", type=Path)
    group.add_argument("--engine-log", type=Path)
    args = parser.parse_args()
    geometry = None
    if args.expected_geometry:
        geometry = old.read(args.expected_geometry.read_bytes())
        need(type(geometry) is list, "expected geometry list")
    if args.engine_log:
        geometry = old.engine_geometry(args.engine_log)
    result = audit(args.trace, args.mode, geometry, args.expected_steps)
    print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"REJECT: {exc}", file=sys.stderr)
        raise SystemExit(2)

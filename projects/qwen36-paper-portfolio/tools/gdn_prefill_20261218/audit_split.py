"""Audit TP4 mixed GDN receipts offline. No import of the plugin or torch."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


PLUGIN = "9332ea42fd760c2a17e83eb22975ff70fbd95e6e48b0f48c99f4c632ea0c75a1"
NATIVE = {
    "gdn.py": "5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed",
    "gdn_attn_builder.py": "66c1475836292660b6502cfcfc08f8a0dcd3e25f4941dcec11d6db0baa96987a",
}
INIT = set("event rank mode every sha pid native".split())
GEOMETRY = ("requests", "scheduled", "spec")
COUNTS = ("contiguous", "interleaved", "fallback", "merge_fallback", "row_splits",
          "views", "direct_merges", "checked", "checked_splits")
STEP = {"event", "rank", "step", "returned", *GEOMETRY, *COUNTS}
MODES = ("verify", "candidate", "observe")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate JSON key " + key)
        result[key] = value
    return result


def read(raw):
    return json.loads(raw, object_pairs_hook=unique)


def check_step(row, rank, number, mode):
    where = f"rank {rank} mixed step {number}: "
    require(type(row) is dict and set(row) == STEP and row["event"] == "mixed",
            where + "failure, missing fields or non-mixed record")
    require(all(type(row[k]) is int and row[k] >= 0 for k in ("rank", "step", *GEOMETRY, *COUNTS)),
            where + "expected unsigned integer counters")
    require(row["rank"] == rank and row["step"] == number and row["returned"] is True,
            where + "rank, sequence or return flag")
    requests, scheduled, spec = (row[k] for k in GEOMETRY)
    require(1 <= spec < requests <= 32 and requests + 2 <= scheduled <= 8064,
            where + "not a valid mixed Q32 batch")
    c, i = row["contiguous"], row["interleaved"]
    require((c,i) == (48,0) or ((c,i) == (0,48) and requests >= 3),
            where + "expected 48 calls sharing the scheduler partition")
    require(row["fallback"] == row["merge_fallback"] == 0, where + "fallback detected")
    active = mode != "observe"
    verify = mode == "verify"
    splits = 6*c if active else 0
    require(row["direct_merges"] == (48 if active else 0) and row["row_splits"] == splits,
            where + "merge or split coverage")
    # The two gate tensors are contiguous [1,T,H]. Both ranges of each
    # are dense. A packed QKVZ projection can leave gaps between QKV rows.
    require((4*c if active else 0) <= row["views"] <= splits, where + "view count")
    require(row["checked"] == (48 if verify else 0)
            and row["checked_splits"] == (splits if verify else 0), where + "unmatched verification")
    return {k:v for k,v in row.items() if k != "rank"}


def rank_trace(path, rank, mode):
    require(path.is_file() and not path.is_symlink(), f"missing regular file for rank {rank}")
    raw = path.read_bytes()
    lines = raw.splitlines()
    require(raw.endswith(b"\n") and len(lines) > 1, f"rank {rank}: empty or interrupted trace")
    init = read(lines[0])
    require(type(init) is dict and set(init) == INIT and init["event"] == "init"
            and type(init["rank"]) is int and init["rank"] == rank
            and type(init["pid"]) is int and init["pid"] > 0, f"rank {rank}: invalid worker identity")
    require(init["native"] == NATIVE and init["sha"] == PLUGIN, f"rank {rank}: unreviewed sources")
    require(init["mode"] == mode and type(init["every"]) is int and init["every"] > 0
            and (mode != "verify" or init["every"] == 1), f"rank {rank}: mode or partial checks")
    steps = [check_step(read(line), rank, n, mode) for n,line in enumerate(lines[1:], 1)]
    return init, steps, sha256(raw).hexdigest()


def engine_geometry(path):
    """Use only the synchronous Q32 MTP1 transport with one draft per active draft row."""
    pattern = (r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
               r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time:")
    items = re.findall(pattern, path.read_text(encoding="utf-8", errors="replace"))
    result, previous = [], None
    for entry in items:
        number, p, x, d, y = map(int, entry)
        require(previous is None or number == previous + 1, "discontinuous engine iterations")
        previous = number
        if not (p and d and y > d):
            continue
        require(y <= 2*d and x > 2*p, f"ambiguous or non-MTP1 shape at iteration {number}")
        result.append(dict(requests=p+d, scheduled=x+y, spec=y-d))
    require(result, "no mixed speculative steps in engine log")
    return result


def provenance(root, mode, every):
    """Tie an in-place mp_run directory to the bytes actually staged for B."""
    arm = root.parent
    plan = arm / "ENTRY_PLAN.json"
    if not plan.exists():
        return None
    raw = plan.read_bytes()
    b = read(raw)
    env = b["plugin_env"]
    key = "gdn_split_probe"
    require(b["arm"] == "B" and b["formal_comparison"] is False
            and env["GDN_SPLIT_MODE"] == mode and env.get("GDN_SPLIT_EVERY", "1") == str(every)
            and Path(env["GDN_SPLIT_OUT"]).name == root.name == key
            and env["VLLM_PLUGINS"].split(",").count(key) == 1, "inconsistent B plan")
    name = key + ".py"
    require(b["plugin_hashes"][name] == PLUGIN == sha256((arm/"site"/name).read_bytes()).hexdigest(),
            "staged plugin drift")
    return sha256(raw).hexdigest()


def audit(root, mode="verify", expected_steps=None, geometry=None):
    require(mode in MODES, "invalid mode")
    require({p.name for p in root.glob("gdn-split-*.jsonl")} ==
            {f"gdn-split-{i}.jsonl" for i in range(4)}, "require exactly TP4 receipt files")
    hashes, pids, reference = {}, [], None
    for rank in range(4):
        path = root / f"gdn-split-{rank}.jsonl"
        init, steps, hashes[path.name] = rank_trace(path, rank, mode)
        pids.append(init["pid"])
        if reference is None:
            reference, every = steps, init["every"]
        else:
            require(steps == reference and init["every"] == every, f"rank {rank}: trace differs from rank 0")
    require(len(set(pids)) == 4, "duplicate worker PID")
    require(any(x["contiguous"] for x in reference), "no continuous split opportunity, merge only")
    if expected_steps is not None:
        require(len(reference) == expected_steps, "external mixed-step count mismatch")
    observed = [{k:row[k] for k in GEOMETRY} for row in reference]
    if geometry is not None:
        require(type(geometry) is list and all(type(g) is dict and set(g) == set(GEOMETRY)
                and all(type(v) is int for v in g.values()) for g in geometry)
                and geometry == observed, "external scheduler geometry mismatch")
    plan = provenance(root, mode, every)
    return dict(schema="gdn-split-audit/v1", mode=mode, every=every, tp=4, worker_pids=pids,
                recorded_mixed_steps=len(reference),
                continuous_steps=sum(x["contiguous"] > 0 for x in reference),
                interleaved_steps=sum(x["interleaved"] > 0 for x in reference),
                max_active_requests=max(x["requests"] for x in reference),
                scheduled_rows=sum(x["scheduled"] for x in reference),
                per_rank={k:sum(x[k] for x in reference) for k in COUNTS},
                geometry_sha256=sha256(json.dumps(observed,sort_keys=True).encode()).hexdigest(),
                external_count_checked=expected_steps is not None or geometry is not None,
                external_geometry_checked=geometry is not None,
                full_recorded_transform_check=mode == "verify", formal_comparison=False,
                model_correctness_checked=False, plan_sha256=plan, plugin=PLUGIN, native=NATIVE,
                traces=hashes)

def self_test():
    from tempfile import TemporaryDirectory

    geometry = [dict(requests=4, scheduled=100, spec=2), dict(requests=3, scheduled=96, spec=1)]
    with TemporaryDirectory() as tmp:
        arm = Path(tmp)
        root = arm/"gdn_split_probe"
        root.mkdir()
        files = [root/f"gdn-split-{i}.jsonl" for i in range(4)]

        def fixture(mode):
            for rank, path in enumerate(files):
                records = [dict(event="init", rank=rank, pid=40+rank, mode=mode, every=1,
                                sha=PLUGIN, native=NATIVE)]
                for number, g in enumerate(geometry,1):
                    c = 48 if number == 1 else 0
                    a, v = mode != "observe", mode == "verify"
                    records.append(dict(event="mixed", rank=rank, step=number, **g, contiguous=c,
                                        interleaved=48-c, fallback=0, merge_fallback=0,
                                        row_splits=6*c*a, views=4*c*a, direct_merges=48*a,
                                        checked=48*v, checked_splits=6*c*v, returned=True))
                path.write_bytes(b"".join(json.dumps(r).encode()+b"\n" for r in records))
            return records

        def reject(**kwargs):
            try:
                audit(root, **kwargs)
            except ValueError:
                return
            raise AssertionError("invalid trace accepted")

        for mode in MODES:
            records = fixture(mode)
            report = audit(root, mode, 2, geometry)
            require(report["full_recorded_transform_check"] == (mode == "verify"), "mode semantics")
        records = fixture("verify")
        reject(mode="candidate")
        reject(expected_steps=1)
        reject(geometry=geometry[::-1])
        bad = [(0,"pid",40), (0,"every",49), (0,"sha","0"*64), (0,"native",{}),
               (1,"returned",False), (1,"step",2), (1,"spec",0), (1,"requests",33),
               (1,"scheduled",99), (1,"fallback",1), (1,"merge_fallback",1),
               (1,"row_splits",287), (1,"checked_splits",287), (1,"checked",47),
               (1,"direct_merges",47), (1,"contiguous",47), (1,"views",289),
               (2,"row_splits",6), (2,"views",1), (2,"checked_splits",True), (2,"event","failure")]
        for n,k,value in bad:
            copy = [x.copy() for x in records]
            copy[n][k] = value
            files[-1].write_bytes(b"".join(json.dumps(x).encode()+b"\n" for x in copy))
            reject()
        fixture("verify")
        good = files[-1].read_bytes()
        files[-1].write_bytes(good.replace(b'"step": 1', b'"step": 1, "step": 1'))
        reject()
        files[-1].write_bytes(good[:-1])
        reject()
        files[-1].write_bytes(good.splitlines(keepends=True)[0])
        reject()
        files[-1].unlink()
        reject()
        fixture("verify")
        log = arm/"server.stdout"
        log.write_text("Iteration(7): 2 context requests, 96 context tokens, 2 generation requests, "
                       "4 generation tokens, iteration elapsed time: 12 ms\n"
                       "Iteration(8): 2 context requests, 94 context tokens, 1 generation requests, "
                       "2 generation tokens, iteration elapsed time: 14 ms\n")
        audit(root, geometry=engine_geometry(log))
        for path in files:
            path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))
        reject(geometry=geometry)
        print("PASS offline receipt controls, all three modes and invalid trace cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="?")
    parser.add_argument("--mode", choices=MODES, default="verify")
    parser.add_argument("--expected-steps", type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--expected-geometry", type=Path)
    group.add_argument("--engine-log", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.trace is None:
        parser.error("TRACE required")
    geometry = None
    if args.expected_geometry:
        geometry = read(args.expected_geometry.read_bytes())
        require(type(geometry) is list, "expected geometry list")
    if args.engine_log:
        geometry = engine_geometry(args.engine_log)
    print(json.dumps(audit(args.trace, args.mode, args.expected_steps, geometry),
                     sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"REJECT: {exc}", file=sys.stderr)
        raise SystemExit(2)

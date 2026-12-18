"""Validate and summarize a fresh run or the archived device logs (standard library)."""
import argparse
import csv
from collections import defaultdict
from decimal import Decimal
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re
from statistics import mean, quantiles

DIMS = [1024, 4096, 16384, 65536, 1048576]
MAIN = "original original:2 plain plain:2 cache cache:2 cache:2@1 poll eventcache:2 batch:2"
WINNER = "542cb3bed1fe9194d4f6f6bb9bc2da3fc7960f662dfe21c9e7ab25428a8e7af5"


def require(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_install(pair, installed, dest):
    meta = json.loads((pair / "winner.json").read_bytes())
    require(re.fullmatch("[0-9a-f]{32}", meta["id"]), "bad build ID")
    build = pair / meta["id"]
    source = build / "examples/add_example/op_host/add_example_tiling.cpp"
    require(sha(source) == meta["tiling_sha256"] == WINNER, "different tiling source")
    require(sha(build / "build" / installed.name) == sha(installed), "different tiling library")
    vendor = installed.parents[7]
    providers = list(vendor.parent.glob("*/op_api/lib/libcust_opapi.so"))
    require(providers == [vendor / "op_api/lib/libcust_opapi.so"], "isolate custom_transformer")
    require(not dest.exists() and all(p not in dest.resolve().parents for p in
            (pair.resolve(), Path(__file__).resolve().parents[3])), "use a fresh external directory")


def blocks(path, modes, rounds, count, io=False):
    data = defaultdict(list)
    passed = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        row = line.split(",")
        if row[0] not in ("DATA", "IO", "PASS"):
            continue
        r = int(row[1])
        n, mode = row[2:4] if io else row[3:5]
        key = (r, int(n), mode)
        require(key not in passed, (path, key, "after PASS"))
        width = 8 if mode == "batch:2" else 1
        if not io:
            require(int(row[2]) == len(passed) and int(row[5]) == width, (path, key, "order"))
        index = int(row[4 if io else 6])
        require(index == len(data[key]), (path, key, "sample index"))
        if row[0] == "PASS":
            require(index == count // width and (io or int(row[7]) == 16777216), (path, key))
            passed[key] = True
            continue
        require(row[0] == ("IO" if io else "DATA") and len(row) == (8 if io else 9), line)
        parts = list(map(float, row[5:] if io else row[7:8]))
        require(all(math.isfinite(x) and x > 0 for x in parts), line)
        if not io:
            event = float(row[8])
            recorded = mode.startswith(("event", "original"))
            require(math.isfinite(event) and (event > 0 if recorded else event == -1), line)
        data[key].append(sum(parts))
    require(set(data) == set(passed) == set(product(range(rounds), DIMS, modes.split())), path)
    return data


def p95(values):
    return quantiles(values, n=100, method="inclusive")[94]


def paired(groups, mode, n=None):
    pairs = [(v, g[r, size, mode]) for g in groups for (r, size, k), v in g.items()
             if k == "plain" and n in (None, size)]
    a, b = ([x for pair in pairs for x in pair[i]] for i in (0, 1))
    return dict(base=mean(a), candidate=mean(b), drop_pct=100 * (1 - mean(b) / mean(a)),
                p95_a=p95(a), p95_b=p95(b), pairs=len(pairs),
                mean_wins=sum(mean(x) > mean(y) for x, y in pairs),
                p95_wins=sum(p95(x) > p95(y) for x, y in pairs))


def trace(folder, modes, count):
    # This operator has precisely one task and synchronization per serial call.
    meta = blocks(folder / "profile.log", modes, 1, count)
    order = list(meta)
    size = len(meta) * (count + 3)

    def single(glob):
        path, = folder.rglob(glob)
        return path

    def rows(glob):
        with single(glob).open(encoding="utf-8-sig", newline="") as src:
            return list(csv.DictReader(src))

    ops = rows("op_summary*.csv")
    tasks = [x for x in rows("task_time*.csv") if x["kernel_type"] == "AI_CORE"]
    events = json.loads(single("msprof*.json").read_bytes())

    def start(x):
        return Decimal(str(x["ts"]))

    def end(x):
        return start(x) + Decimal(str(x["dur"]))

    def calls(name):
        return sorted((x for x in events if x["name"] == name and x["ph"] == "X"), key=start)

    launch = calls("AscendCL@aclnnAddExample")
    sync = calls("AscendCL@aclrtSynchronizeStream")
    kernels = calls("AddExample")
    queries = calls("AscendCL@aclrtStreamQuery")
    require(all(len(s) == size for s in (ops, tasks, launch, sync, kernels)), folder)
    values = defaultdict(list)
    q = 0
    for j, (op, task) in enumerate(zip(ops, tasks)):
        block, iteration = divmod(j, count + 3)
        _, n, mode = order[block]
        require(op["OP Type"] == "AddExample" and op["Task Type"] == "AI_CORE"
                and op["Device_id"] == "0" and int(op["Block Num"]) == 8
                and op["Output Shapes"].strip('" ') == f"{n},1,1,1"
                and op["Task ID"] == task["task_id"] and op["Stream ID"] == task["stream_id"]
                and Decimal(op["Task Duration(us)"]) == Decimal(task["task_time(us)"])
                and abs(Decimal(op["Task Start Time(us)"]) - start(kernels[j])) < Decimal(".003"),
                (folder, j, "task mismatch"))
        post = end(launch[j])
        require(post <= start(sync[j]) and
                (j + 1 == size or end(sync[j]) <= start(launch[j + 1])), (folder, j, "call order"))
        first = q
        while q < len(queries) and start(queries[q]) < start(sync[j]):
            require(post <= start(queries[q]) and end(queries[q]) <= start(sync[j]), (folder, j))
            q += 1
        require(1 <= q - first <= 32 if mode == "poll" else q == first, (folder, j, "poll"))
        if iteration >= 3:
            values[mode].append((float(task["task_time(us)"]), float(end(sync[j]) - post),
                                 float(sync[j]["dur"]), q - first,
                                 sum(float(x["dur"]) for x in queries[first:q])))
    require(q == len(queries), "extra queries")
    print(folder.name, size, "including warmups. Mode, task_us, wait_us, sync_us, queries, query_us")
    for mode, samples in values.items():
        print(mode, *(round(mean(col), 3) for col in zip(*samples)))


def analyze(root):
    for name, modes, processes, rounds, count in [
            ("confirm", MAIN, 6, 2, 240), ("retest", "plain plain:2 cache:2 poll", 3, 2, 400),
            ("io", "plain plain:2 cache cache:2", 1, 8, 64),
            ("poll_io", "plain cache:2 poll", 1, 6, 64)]:
        io = name in ("io", "poll_io")
        group = [blocks(root / name / ("samples.log" if io else f"trial{i}.log"),
                        modes, rounds, count, io) for i in range(processes)]
        for mode in ("plain:2", "cache", "cache:2", "poll"):
            if mode not in modes.split():
                continue
            for n in [None, *DIMS]:
                result = paired(group, mode, n)
                print(name, mode, n or "all", " ".join(f"{k}={round(v, 3)}" for k, v in result.items()))
    trace(root / "trace", "plain plain:2 cache:2", 20)
    trace(root / "poll_trace", "plain cache poll cache:2", 32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("root", nargs="?", type=Path)
    action.add_argument("--check-install", nargs=3, type=Path, metavar=("PAIR", "LIB", "DEST"))
    args = parser.parse_args()
    if args.check_install:
        check_install(*args.check_install)
    else:
        analyze(args.root)

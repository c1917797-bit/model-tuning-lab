"""Read the actual timed engine traces. Count risk, never certify graph routing."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

RUNS = {
    "Q32": ("tw26-cm.0sA8Nq8d", 520, 849, 532480,
            "fbdd41b5ab713b5cae0e6e5c0ce0f59d2e97493c475d6b281868841f997b61db",
            "9c3b56fb04bf2454b38f3fc536b813a6be0d762fb568984eb8081b832982dffe"),
    "Q64": ("tw53-m1.wDAnx3gO", 560, 1502, 2097152,
            "2a5d3ba520b651f1b2b0411b4de90e6b96289b306b42c6c1840a4fc24cd03074",
            "00ae6421e5268e0a35dad572fb94927eef29afb7f9ac9ea65b49deff7effb09b"),
}
PAT = re.compile(r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
                 r"(\d+) generation requests, (\d+) generation tokens")
GRAPH = [2, 4, 8, 16, 24, 32, 48, 64]
PER_DOWN = 4352 * 5120 * 2


def need(test):
    if not test:
        raise ValueError("unrecognized S26/S53 flight")


def pinned(p, expected):
    need(p.resolve() == p and p.is_file())
    data = p.read_bytes()
    need(hashlib.sha256(data).hexdigest() == expected)
    return data


def count(rows, start, total, context):
    need(len(rows) == total and [r[0] for r in rows] == list(range(total)))
    need(0 < start < total and not rows[start-1][1] and rows[start][1] > 0)
    main = rows[start:]
    need(sum(r[2] for r in main) == context)
    for _, p, c, d, g in main:
        need(0 < p+d <= 32 and 0 < c+g <= 8064 and bool(p) == bool(c)
             and bool(d) == bool(g) and 0 <= p <= c and 0 <= d <= g <= 2*d)
    decode = Counter(g for _, p, _, _, g in main if not p)
    down = [i for i, p, c, d, g in main if 33 <= c+g <= 48]
    # Include the potential padded full graphs separately. Engine counters
    # cannot prove which paths or heights actually ran on the worker.
    q_raw = [i for i, _, c, _, g in main if c+g == 32]
    q_possible = [i for i, p, c, d, g in main if c+g == 32 or
                  (not p and 24 < g <= 32)]
    need(decode)
    return dict(main_steps=len(main), context_rows=context,
                raw_decode_peak=max(decode), decode_steps=sum(decode.values()),
                down_risk=down, qkv_risk=q_raw, qkv_with_possible_padding=q_possible,
                conditional_down_materialized_bytes=len(down)*63*PER_DOWN,
                extra_all_down_copies_bytes=63*PER_DOWN, raw_only=True,
                device_path_proven=False, fallback_is_measured=False)


def report(d):
    out = {}
    for key, (owner, start, total, context, log, plan) in RUNS.items():
        root = d.parent/owner/"candidate"
        lines = pinned(root/"server.stdout", log).decode(errors="replace")
        argv = json.loads(pinned(root/"ENTRY_PLAN.json", plan))["argv"]
        cfg = json.loads(argv[argv.index("--compilation-config")+1])
        need(cfg["cudagraph_mode"] == "FULL_DECODE_ONLY" and cfg["cudagraph_capture_sizes"] == GRAPH)
        rows = [tuple(map(int, t)) for t in PAT.findall(lines)]
        need(len(rows) == lines.count("Iteration("))
        out[key] = count(rows, start, total, context)
    return out


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]).resolve(strict=True)), sort_keys=True))

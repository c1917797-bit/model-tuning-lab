"""Audit native-v1 / candidate-v2 same-frame diagnostics, never end-to-end speed."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median

import fia_v2_probe as plugin

check = plugin.check


def rank_data(rows, rank, mode, digest):
    check(rows and rows[0]["event"] == "init" and rows[0]["plugin"] == digest
          and rows[0]["backend"] == plugin.BACKEND and rows[0]["adaptor"] == plugin.ADAPTOR
          and rows[0]["mode"] == mode and all(r["rank"] == rank for r in rows), "identity")
    check(len(rows) > 1 and (len(rows) - 1) % 16 == 0, "partial step")
    frames, samples = [], []
    for i, row in enumerate(rows[1:]):
        step, index = i // 16 + 1, i % 16
        expected = ("ABBA" if step % 2 else "BAAB") if index == ((step - 1) % 16) else (
            "AB" if mode == "full" else "A")
        check(row["event"] == "score" and (row["step"], row["index"]) == (step, index)
              and row["order"] == expected and row["exact"] is (True if "B" in expected else None),
              "coverage or comparison")
        p, d, n, page, q, kv = (row[k] for k in ("prefills", "decodes", "rows", "page", "q", "kv"))
        check(p > 0 and d > 0 and len(q) == len(kv) == p + d
              and q[-1] == n and page in (128, 896)
              and all(0 < b-a <= c for a, b, c in zip([0]+q, q, kv)), "lengths")
        desc = (p, d, n, page, tuple(q), tuple(kv))
        if not index:
            frames.append(desc)
        check(desc == frames[-1], "geometry changes inside a frame")
        ms = row["ms"]
        check(len(ms) == (4 if len(expected) == 4 else 0)
              and all(type(t) in (float, int) and math.isfinite(t) and t > 0 for t in ms),
              "bad event durations")
        if ms and step > 1:
            sample = {}
            for offset in (0, 2):
                kind = expected[offset:offset+2]
                times = dict(zip(kind, ms[offset:offset+2]))
                sample[kind] = times["A"], times["B"]
            samples.append(sample)
    return frames, samples


def server_frames(text):
    pattern = (r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
               r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time:")
    events = [tuple(map(int, row)) for row in re.findall(pattern, text)]
    check(events and all(b[0] == a[0]+1 for a, b in zip(events, events[1:])), "server gap")
    return [(p, d, c+g) for _, p, c, d, g in events if p and d]


def summarize(samples):
    # A per-rank paired latency ratio is a diagnostic of local kernel opportunity.
    # Do not sum time across TP ranks, compare disjoint shapes or infer model speed.
    result = {}
    for kind in ("AB", "BA"):
        pairs = [s[kind] for s in samples]
        result[kind] = dict(median_v1_ms=median(a for a, _ in pairs),
                            median_v2_ms=median(b for _, b in pairs),
                            median_v2_over_v1=median(b / a for a, b in pairs))
    return result


def audit(root):
    planfile = root / "ENTRY_PLAN.json"
    plan = json.loads(planfile.read_bytes())
    spec = plan["spec"]["plugins"]
    digest = plugin.digest(plugin.__file__)
    directory = root / "q38_fia_v2"
    check(len(spec) == 1 and spec[0]["key"] == directory.name and spec[0]["module"] == "fia_v2_probe"
          and plan["arm"] == "B" and plan["formal_comparison"] is False
          and plan["plugin_hashes"] == {"fia_v2_probe.py": digest}
          and plugin.digest(root / "site" / "fia_v2_probe.py") == digest, "staging")
    mode = spec[0]["env"]["Q38_FIA_V2_MODE"]
    check(mode in ("sample", "full") and plan["plugin_env"]["Q38_FIA_V2_MODE"] == mode
          and Path(plan["plugin_env"]["Q38_FIA_V2_TRACE"]).resolve() == directory.resolve(), "env")
    paths = [planfile, root / "server.stdout", root / "server.stderr", root.parent / "exit_code"]
    check(json.loads(paths[-1].read_bytes()) == 0, "unsuccessful stage")
    server = server_frames("\n".join(f.read_text(errors="replace") for f in paths[1:3]))
    all_frames, samples, pids = [], [], set()
    for rank in range(4):
        path = directory / f"rank-{rank}.jsonl"
        paths.append(path)
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        frames, trial = rank_data(rows, rank, mode, digest)
        check(server == [frame[:3] for frame in frames], "server disagrees")
        all_frames.append(frames)
        samples.append(trial)
        pids.add(rows[0]["pid"])
    check(len(pids) == 4 and all(fs == all_frames[0] for fs in all_frames), "TP geometry")
    frames = all_frames[0]
    count = 16 if mode == "full" else 1
    timing = [summarize(rank) for rank in samples] if len(frames) >= 5 else None
    return dict(diagnostic_only=True, model_output="native_v1", mode=mode, ranks=4,
                mixed_steps=len(frames), checked_calls_per_rank=count * len(frames),
                distinct_words_checked_per_rank=sum(f[2] for f in frames)*1536*count,
                page_steps=Counter(f[3] for f in frames), warmup_steps=1,
                measured_frames_per_rank=len(frames)-1,
                rank_order_timing=timing, plugin=digest, audit=plugin.digest(__file__),
                files={f.name: plugin.digest(f) for f in paths})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    print(json.dumps(audit(parser.parse_args().candidate), allow_nan=False, sort_keys=True))

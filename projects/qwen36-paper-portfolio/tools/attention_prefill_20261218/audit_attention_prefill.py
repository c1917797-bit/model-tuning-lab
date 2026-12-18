"""Reconcile four TP worker logs. This checks activation, never throughput."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import attention_prefill as plugin


def check(rows, rank, mode, digest):
    p = plugin.require
    head = rows[0]
    p(head["event"] == "init" and head["mode"] == mode and head["plugin_sha"] == digest
      and head["backend_sha"] == plugin.BACKEND_SHA and head["adaptor_sha"] == plugin.ADAPTOR_SHA,
      "wrong plugin or backend")
    p(all(r["rank"] == rank for r in rows), "rank mismatch")
    events = []
    for r in rows[1:]:
        if r["event"] == "skip":
            continue
        p(r["event"] == mode and r["prefills"] > 0 and r["decodes"] >= 0 and
          r["phase"] == ("mixed" if r["decodes"] else "prefill") and
          r["rows"] > 0 and r["bf16_words"] == 6 * 256 * r["rows"], "unexpected geometry")
        p(r["exact"] is (True if mode != "direct" else None), "invalid compare")
        p(r["page"] in (128, 896), "unexpected physical page")
        events.append(tuple(r[k] for k in ("phase", "prefills", "decodes", "rows", "kv_max", "page")))
    counts = Counter(event[0] for event in events)
    p(counts["mixed"] > 0, "no mixed prefill activation")
    p(mode != "shadow" or max(counts.values()) == 1, "duplicate shadow event")
    if mode == "verify":
        p(not any(r["event"] == "skip" for r in rows) and not counts["prefill"] and len(events) % 16 == 0 and
          all(len(set(events[i:i+16])) == 1 for i in range(0, len(events), 16)), "incomplete mixed batch")
    return events


def check_server(text, events):
    pattern = (r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
               r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time:")
    frames = [tuple(map(int, row)) for row in re.findall(pattern, text)]
    plugin.require(frames and all(b[0] == a[0] + 1 for a, b in zip(frames, frames[1:])), "server gap")
    mixed = [(p, d, q + g) for _, p, q, d, g in frames if p and d]
    plugin.require(mixed and mixed == [e[1:4] for e in events[::16]], "mixed server frames differ")
    return len(mixed)


def audit(directory, mode, server=None):
    digest = plugin.file_sha(plugin.__file__)
    logs, paths = [], {}
    for rank in range(4):
        path = directory / f"rank-{rank}.jsonl"
        paths[path.name] = plugin.file_sha(path)
        rows = [json.loads(row) for row in path.read_bytes().splitlines()]
        logs.append(check(rows, rank, mode, digest))
    plugin.require(all(r == logs[0] for r in logs[1:]), "rank geometry differs")
    events = logs[0]
    server_checked = None
    if server is not None:
        plugin.require(mode == "verify", "server geometry check requires verify mode")
        text = "\n".join((server / f"server.{k}").read_text(errors="replace") for k in ("stdout", "stderr"))
        server_checked = check_server(text, events)
    words = sum(e[3] * 6 * 256 for e in events)
    return dict(mode=mode, ranks=4, diagnostic_only=True, files=paths, plugin_sha=digest,
                calls_per_rank=Counter(e[0] for e in events), bf16_words_per_rank=words,
                page_histogram=Counter(e[5] for e in events), server_checked_steps=server_checked,
                checked_words_per_rank=words if mode != "direct" else 0,
                avoided_assignment_payload_bytes_per_rank=2 * words if mode == "direct" else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("mode", choices=("shadow", "direct", "verify"))
    parser.add_argument("--server", type=Path, help="candidate directory with native iteration logs")
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.mode, args.server), sort_keys=True))

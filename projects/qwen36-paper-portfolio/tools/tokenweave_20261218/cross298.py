"""Reopen the original free BS32 triples. Read-only and aggregate-only.

Run on the evidence host with one argument, the paired-experiment root E.
Each matrix row compares one service against three columns in original
round order. Cross-round cells are diagnostics, never replacement pairs.

Conditional on one input, let J be a uniform hidden reference round. For
any output Y independent of J, P(Y = A_J) is a weighted average of the
empirical frequencies of entire A sequences. It is at most the largest
frequency. This applies to randomized Y too. It is not a bound on a lucky
diagonal pairing or a model of future arrival distributions.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import free_compare as fc
from q64_audit import check, closed, compare_streams, digest, read


OLD = "tw202-pairs.byqoKWRE"
NEW = "tw202-pairs.m252.ktQkzmg5"
REPORTS = {
    (OLD, 32): "fe15c4735955e292d0f95063eb22697c121ae466440c30e47d62ca04224bf0e8",
    (OLD, 64): "6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c",
    (NEW, 64): "d78642aaf1488b5c743158d87a9aace89eb0d11422f002e02c8b97dca9729583",
}
WHEEL = {
    32: "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f",
    64: "fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93",
}
N, TOKENS, ROUNDS = 32, 512, 3


def _report(base, folder, k):
    p = base/folder/f"report{k}.json"
    check(p.resolve(strict=True) == p and digest(p) == REPORTS[folder, k], "formal report")
    obj = read(p)
    check(len(obj["pairs"]) == len(obj["free_schedule"]) == ROUNDS
          and all(len(pair) == 2 for pair in obj["pairs"]), "three original pairs")
    return obj


def _tree(root):
    # Same serialized mapping as run162.tree, without importing a launcher.
    files = {}
    for path in sorted(root.rglob("*")):
        check(not path.is_symlink() and (path.is_dir() or path.is_file()), "unsafe evidence path")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = digest(path)
    check("ENTRY_PLAN.json" in files and "client/CLIENT_RESULT.json" in files, "incomplete service")
    return sha256(json.dumps(files, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _service(base, k, number, arm, rec):
    owner = base/rec["owner"]
    role = "native" if arm == "A" else "candidate"
    home = owner/role
    expected = None if arm == "A" else WHEEL[k]
    check(owner.parent == base and home.resolve(strict=True) == home and
          (rec["profile"], rec["round"], rec["arm"]) == (k, number, arm) and
          rec["wheel"] == expected and rec["diagnostic"] is False and rec["eligible"] is True and
          rec["output_tokens"] == N*TOKENS and rec["peak_http"] == N, "measurement role")
    closed(owner)
    check(_tree(home) == rec["tree"], "service contents")
    entry = read(home/"ENTRY_PLAN.json")
    slot = entry["slot"]
    check(entry["owner"] == owner.name and entry["profiling"] is False and
          (slot["profile"], slot["round"], slot["arm"], slot["common"]) ==
          (k, number, arm, rec["protocol"]) and (slot["wheel"] or {}).get("sha256") == expected,
          "launch binding")
    check(read(home/"cleanup.json") == dict(pid=read(home/"pid.json")["pid"], server_exit=0),
          "service cleanup")
    client = home/"client"
    receipt = client/"CLIENT_RESULT.json"
    check(digest(receipt) == rec["receipt"] == rec["client_sha256"], "HTTP receipt")
    result = read(receipt)
    check(result["arm"] == role and result["intent"] == "paired" and result["round_id"] == number
          and result["binding"] == slot["common"] and result["qualification"] == entry["qualification"]
          and result["diagnostic_only"] is False and result["error"] is None
          and len(result["warmups"]) == 2 and len(result["measured"]) == result["concurrency"] == N,
          "not a free paired client")
    responses = []
    for i, (name, summary) in enumerate(zip(fc.KEYS, result["warmups"]+result["measured"], strict=True)):
        # fc.case verifies the POST and SSE digests, HTTP identity, packet
        # boundaries, [DONE], length finish, APC, usage and exactly 512 IDs.
        row = fc.case(client/name, summary, k*1024, i >= 2)
        check(summary["key"] == name and summary["response_id"] == row["response"] and
              summary["output_tokens"] == TOKENS and summary["submit_ns"] == row["submit"] and
              summary["done_ns"] == row["end"], "request and response identity")
        responses.append(row)
    timed = responses[2:]
    check(len({x["response"] for x in responses}) == N+2 and
          responses[0]["end"] <= responses[1]["submit"] <= responses[1]["end"] <= result["release_ns"]
          <= min(x["submit"] for x in timed) and max(x["submit"] for x in timed) < min(x["first"] for x in timed),
          "warmup or concurrent release")
    body = tuple(x["request"] for x in responses)
    check(fc.sha("".join(body).encode()) == fc.INPUTS[k*1024][1], "ordered raw request set")
    return body, [dict(request_sha256=r["request"], output_token_ids=r["ids"]) for r in responses]


def _measured(rows, expected):
    check(len(rows) == len(expected) == N+2 and
          tuple(x["request_sha256"] for x in rows) == expected, "cross-run prompt mismatch")
    sequences = tuple(tuple(x["output_token_ids"]) for x in rows[2:])
    check(all(len(seq) == TOKENS and all(type(t) is int and t >= 0 for t in seq)
              for seq in sequences), "incomplete output")
    return sequences


def _read(base, k, seen):
    report = _report(base, NEW if k == 64 else OLD, k)
    if k == 64:
        old = _report(base, OLD, 64)
        check([p[0] for p in report["pairs"]] == [p[0] for p in old["pairs"]],
              "S252 must reuse the original S206 native arms")
    streams = {"A": [], "B": []}
    binding = inputs = None
    for number, (pair, reference) in enumerate(zip(report["pairs"], report["free_schedule"], strict=True), 1):
        trial = []
        for arm, rec in zip("AB", pair, strict=True):
            check(rec["owner"] not in seen and rec["receipt"] not in seen, "reused service or receipt")
            seen.update((rec["owner"], rec["receipt"]))
            current = tuple(rec[x] for x in ("protocol", "inputs", "argv", "base_env"))
            if binding is None:
                binding = current
            check(all(current) and current == binding, "changed deployment")
            prompts, rows = _service(base, k, number, arm, rec)
            if inputs is None:
                inputs = prompts
            streams[arm].append(_measured(rows, inputs))
            trial.append(rows)
        # Preserve the formal report, including each first divergence.
        check(compare_streams(fc.KEYS, *trial) == reference, "diagonal evidence mismatch")
    return streams["A"], streams["B"]


def _bound(runs):
    kinds = Counter()
    full = positions = 0
    for three in zip(*runs, strict=True):
        counts = Counter(three)
        kinds[len(counts)] += 1
        full += max(counts.values())
        # A separate, looser per-position ceiling. This is not a realizable
        # answer and we never choose, store or return the most frequent ID.
        positions += sum(max(Counter(ids).values()) for ids in zip(*three, strict=True))
    return dict(requests_by_distinct_sequences=[kinds[i] for i in (1, 2, 3)],
                sequence_upper=full, sequence_denominator=N*ROUNDS,
                sequence_misses_lower=N*ROUNDS-full, position_upper=positions,
                position_denominator=N*ROUNDS*TOKENS, position_misses_lower=N*ROUNDS*TOKENS-positions)


def _cell(left, right):
    exact = same_position_differences = 0
    for x, y in zip(left, right, strict=True):
        if x == y:
            exact += 1
        else:
            same_position_differences += sum(i != j for i, j in zip(x, y, strict=True))
    return exact, same_position_differences


def _aggregate(cells):
    return dict(requests=len(cells)*N, exact=sum(x for x, _ in cells),
                positions=len(cells)*N*TOKENS, position_differences=sum(y for _, y in cells))


def _matrix(left, right, same_arm):
    cells = [[_cell(a, b) for b in right] for a in left]
    out = dict(exact=[[v[0] for v in row] for row in cells],
               position_differences=[[v[1] for v in row] for row in cells])
    if same_arm:
        out["distinct_pairs"] = _aggregate([v for i, row in enumerate(cells)
                                             for j, v in enumerate(row) if i < j])
    else:
        out["paired"] = _aggregate([row[i] for i, row in enumerate(cells)])
        out["cross_round"] = _aggregate([v for i, row in enumerate(cells)
                                          for j, v in enumerate(row) if i != j])
        out["all_cells"] = _aggregate([v for row in cells for v in row])
    return out


def summarize(a, b):
    check(len(a) == len(b) == ROUNDS and all(len(rows) == N and
          all(isinstance(x, tuple) and len(x) == TOKENS for x in rows) for runs in (a, b) for rows in runs),
          "both triples at BS32 and 512 outputs")
    bounds = {"A": _bound(a), "B": _bound(b)}
    ab = _matrix(a, b, False)
    # All cross-product cells weight the unknown reference round uniformly.
    # No such assertion is made for just the three prespecified pairs.
    for ceiling in bounds.values():
        check(ab["all_cells"]["exact"] <= ROUNDS*ceiling["sequence_upper"] and
              ab["all_cells"]["position_differences"] >= ROUNDS*ceiling["position_misses_lower"],
              "independent cross-product check")
    return dict(AA=_matrix(a, a, True), BB=_matrix(b, b, True), AB=ab, blind_reference=bounds,
                outside_native=sum(y not in x for i, x in enumerate(zip(*a, strict=True))
                                   for y in (r[i] for r in b)))


def audit(base):
    root = Path(base).resolve(strict=True)
    seen = set()
    by_length = {}
    for k in (32, 64):
        result = summarize(*_read(root, k, seen))
        by_length[str(k)] = dict(result, source="S206" if k == 32 else "S252",
                                 candidate="0.2.0" if k == 32 else "0.2.1")
    check(len(seen) == 24, "expected twelve unique services and receipts")
    return dict(schema="q38.cross298.v1", rounds=[1, 2, 3], requests_per_cell=N,
                output_length=TOKENS, warmups_excluded_per_service=2, services=12,
                matrices="Rows and columns follow original round order. Only AB diagonal is paired.",
                positions="Count unequal token IDs at identical offsets. No alignment or edit distance.",
                blind_assumption="Uniform hidden historical reference round independent of output given input.",
                upper_scope="Empirical expectation only. Position ceiling need not yield any valid sequence.",
                formal_change=False, lossless_certified=False, profiles=by_length)


if __name__ == "__main__":
    check(len(sys.argv) == 2, "usage: cross298.py E")
    print(json.dumps(audit(sys.argv[1]), sort_keys=True, allow_nan=False))

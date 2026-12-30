"""Audit paired LongBench v2 responses against the frozen public 0shot requests.

The audit is a veto, never an independent release sign-off. It consumes the
sealed per-item records, not free text, and does not change the official parser.
Reference: https://github.com/THUDM/LongBench/blob/main/pred.py
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

BASE = "68a162252bc9ff71d5d7abca3d69bb31aac3c35f832d657a2866f2018b8a6950"
# Each entry binds all 503 item IDs, lengths, length groups and original
# serialized request digests. The requests include the full rendered prompt
# IDs, generation settings and EOS policy. Local filesystem paths may differ.
INPUTS = {
    32: "ef4b5410868c3f9eb4cfce5b2a5bad68b15e91fd3a704a27ae3899b49bcebbec",
    64: "8d432d9aaf95b5edde99c29a6999a79dda728c15a80ee2aef583203a8e242dcc",
}
SOURCE = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"


def need(ok, what):
    if not ok:
        raise ValueError(what)


def original_requests(rows):
    """Canonical identity of the requests, independent of response arrival order."""
    data = [[r["number"], r["id"], r["n"], r["group"], r.get("request_sha256")]
            for r in sorted(rows, key=lambda x: x["number"])]
    return sha256(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def summarize(rows, arm):
    n = len(rows)
    need(n > 0, "empty cohort")
    correct = parsed = complete = cut = 0
    for item in rows:
        rec = item[arm]
        grade, pred, finish = rec["grade"], rec["pred"], rec["finish"]
        length = rec["completion_tokens"]
        need(type(length) is int and 0 < length <= 128 and finish in {"length", "stop"},
             "invalid completion")
        need((grade == "U" and pred is None) or
             (grade in {"T", "F"} and pred in {"A", "B", "C", "D"}), "invalid grade")
        correct += grade == "T"
        parsed += grade != "U"
        cut += finish == "length"
        complete += grade != "U" and finish == "stop"
    return dict(n=n, correct=correct, accuracy_pct=100*correct/n,
                unparsed=n-parsed, cut=cut, complete_parsed=complete,
                coverage_ok=100*complete >= 99*n)


def loss(a, b, n):
    """Use a strict rational comparison, not rounded scores or percentage points."""
    need(all(type(v) is int for v in (a, b, n)) and n > 0 and 0 <= a <= n and 0 <= b <= n,
         "invalid totals")
    return dict(relative_loss_pct=100*(a-b)/a if a else None,
                accuracy_delta_pp=100*(b-a)/n,
                score_ok=bool(a) and 100*(a-b) < a, old_nondecreasing=(b >= a))


def check(record):
    k, q = record["profile"], record["quality"]
    rows = q["paired_items"]
    need(k in (32, 64) and q["complete"] is True and len(rows) == 503, "expected a full run")
    need(all(type(r["number"]) is int for r in rows) and
         {r["number"] for r in rows} == set(range(1, 504)) and
         len({r["id"] for r in rows}) == 503, "missing or duplicate items")
    # Older receipts omit the template digest. The complete request digest is
    # mandatory even then, and contradicting explicit metadata is never OK.
    for metadata in (record, q):
        need(metadata.get("template_sha256", BASE) == BASE and
             metadata.get("source_sha256", SOURCE) == SOURCE, "unexpected template or data")
    need(original_requests(rows) == INPUTS[k], "original 0shot requests required")
    for r in rows:
        need(type(r["n"]) is int and 0 < r["n"] <= k*1024 and
             r["group"] == ("target" if r["n"] == k*1024 else "short"), "length group")
    target = [r for r in rows if r["group"] == "target"]
    need(len(target) == {32:392, 64:321}[k], "target count")
    result = dict(original_requests_sha256=INPUTS[k])
    for label, group in (("all", rows), ("target", target)):
        arms = {a:summarize(group, a) for a in "AB"}
        for a in "AB":
            saved = q[label][a]
            need((arms[a]["correct"], arms[a]["unparsed"], arms[a]["cut"]) ==
                 (saved["correct"], saved["unparsed"], saved["length_finish"]), "totals drift")
        moves = [r["number"] for r in group
                 if r["A"]["grade"] == "T" and r["B"]["grade"] != "T"]
        gains = [r["number"] for r in group
                 if r["A"]["grade"] != "T" and r["B"]["grade"] == "T"]
        result[label] = dict(arms, **loss(arms["A"]["correct"], arms["B"]["correct"], len(group)),
                             regressed=moves, gained=gains,
                             coverage_ok=all(v["coverage_ok"] for v in arms.values()))
    result["within_loss_limit"] = all(result[g]["score_ok"] for g in ("all", "target"))
    result["answer_checks_ok"] = result["within_loss_limit"] and all(
        result[g]["coverage_ok"] for g in ("all", "target"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="action", required=True)
    mode.add_parser("check").add_argument("receipt", type=Path)
    args = parser.parse_args()
    result = check(json.loads(args.receipt.read_bytes()))
    print(json.dumps(result, sort_keys=True))
    return 0 if result["answer_checks_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

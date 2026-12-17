"""Audit stable-native disagreements from the dev5 A1/A2/B diagnostic.

Arguments match audit_hypic_aa.py. All positions, event indices and client
ranks are one-based. Exit 2 retains the strict disagreement verdict. The
--self-test path needs no model, device, server or retained evidence.
"""
import argparse
import json
from pathlib import Path
import sys

import audit_hypic_34 as gate
import audit_hypic_aa as aa
from audit_hypic_34 import require


SOURCE = "9fa75d60e0dfb59c0edf230a440ed3ec54a44373e47f5aa94feb58dde625b54c"
ARMS = ("A1", "A2", "B")
HISTORICAL = ["request-00", "request-14", "request-17", "request-22", "request-23"]


def load_rows(root, metrics, order):
    """Bind the reopened receipts to the validated response and clock order."""
    rows, responses = {}, {}
    for key in gate.KEYS:
        row = gate.read(root/"client"/key/"receipt.json")
        require(row["key"] == key, "changed request binding")
        row["apc"] = row["usage"][0]["prompt_tokens_details"]["cached_tokens"]
        require(row["apc"] == (32256 if key == "warmup-01" else 16128), f"APC {key}")
        rows[key] = row
        responses[key] = row["sse_sha256"]
    require(gate.digest(responses) == metrics["sse_index_sha256"]
            and gate.digest([r["output_token_ids"] for r in rows.values()]) == metrics["output_ids_sha256"],
            "receipt changed after SSE verification")
    measured = {k: v for k, v in rows.items() if k.startswith("request-")}
    clocks = {k: dict(submit_ns=v["submit_ns"], ttft_ns=next(
        e["received_ns"] for e in v["events"] if e["token_ids"]) - v["submit_ns"])
              for k, v in measured.items()}
    require(aa.order(clocks) == order, "different submission or first-token order")
    return rows


def event_at(row, position):
    """Locate a token by summing returned IDs, not by indexing SSE events."""
    ids, widths, packet = [], [], None
    clock = row["submit_ns"]
    for index, event in enumerate(row["events"], 1):
        group = event["token_ids"]
        if group is None or group == []:
            continue
        require(isinstance(group, list) and all(type(t) is int and t >= 0 for t in group)
                and event["response_id"] == row["response_id"]
                and clock <= event["received_ns"] <= row["done_ns"], "token event identity or clock")
        clock = event["received_ns"]
        start = len(ids) + 1
        ids.extend(group)
        widths.append(len(group))
        if start <= position <= len(ids):
            packet = dict(event=index, group=len(widths), start=start, width=len(group),
                          offset=position-start+1, token_ids=group)
    require(packet and ids == row["output_token_ids"], "event sequence does not reconstruct all token IDs")
    i = packet["group"] - 1
    packet["previous_width"] = widths[i-1] if i else None
    packet["next_width"] = widths[i+1] if i+1 < len(widths) else None
    return packet


def select(batches):
    a1, a2, b = batches
    return sorted(key for key in gate.KEYS if a1[key]["output_token_ids"] ==
                  a2[key]["output_token_ids"] != b[key]["output_token_ids"])


def explain(key, batches, orders, hits):
    records = [arm[key] for arm in batches]
    require(len({r["request_sha256"] for r in records}) == 1 and len({r["apc"] for r in records}) == 1,
            "different input or APC")
    x, y, z = [r["output_token_ids"] for r in records]
    require(len(x) == len(y) == len(z) == 512 and x == y and x != z, "not a stable-native disagreement")
    p = next(i for i, (a, b) in enumerate(zip(x, z)) if a != b)
    detail = {}
    for arm, row, order in zip(ARMS, records, orders):
        packet = event_at(row, p+1)
        if key.startswith("request-"):
            packet.update(submit_rank=order["submit_order"].index(key)+1,
                          first_token_rank=order["first_token_order"].index(key)+1)
        detail[arm] = packet
    return dict(key=key, position=p+1, ids=[x[p], y[p], z[p]], prefix_sha256=gate.digest(x[:p]),
                request_sha256=records[0]["request_sha256"], apc=records[0]["apc"],
                directly_reused_rows=hits.get(key, 0), events=detail)


def evaluate(first, second, candidate, inputs, tools):
    proof = aa.evaluate(first, second, candidate, inputs, tools)
    roots = [gate.locate(p) for p in (first, second, candidate)]
    rows = [load_rows(*args) for args in zip(roots, proof["metrics"], proof["order"])]
    coverage = gate.coverage(roots[2]/"workers", rows[2], gate.freeze(inputs), SOURCE)
    require(coverage["status"] == "VERIFIED_L0_NORM_ONLY", "expected verified dev5 norm-only receipts")
    hits = coverage["measured_norm_rows_by_key"]
    selected = select(rows)
    require(selected == proof["different_from_both_among_AA_matches"], "different AA subset")
    checks = proof["comparisons"]
    by_key = {r["key"]: r for r in checks["A1_B"]["mismatches"]}
    details = [explain(k, rows, proof["order"], hits) for k in selected]
    for entry in details:
        check = by_key[entry["key"]]
        require(check["position"] == entry["position"] and check["prefix_sha256"] == entry["prefix_sha256"]
                and check["native"] == entry["ids"][0] and check["candidate"] == entry["ids"][2],
                "AA first difference did not reproduce")
    return dict(runs=proof["runs"], arms=ARMS, source_sha256=SOURCE, input_sha256=gate.INPUT,
                runtime_sha256=proof["runtime_sha256"],
                sse_index_sha256=[r["sse_index_sha256"] for r in proof["metrics"]],
                matching_streams={k: v["stream_matches"] for k, v in checks.items()},
                historical_five_reproduced=selected == HISTORICAL,
                measured_norm_hits=hits, hit_intersection=sorted(set(selected).intersection(hits)),
                cases=details, formal_accepted=False, mtp_acceptance_proven=False,
                interpretation="One-based client orders and SSE groups only. Group widths cannot prove MTP "
                               "acceptance, server batching or attribution to HYPIC.")


def self_test():
    sample = {key: dict(request_sha256=gate.digest(key), apc=16128, output_token_ids=list(range(512)))
              for key in gate.KEYS}
    a2, trial = [json.loads(json.dumps(sample)) for _ in range(2)]
    for key in HISTORICAL:
        trial[key]["output_token_ids"][21] = 9999
    a2["request-13"]["output_token_ids"][29] = 27
    trial["request-13"]["output_token_ids"][29] = 27
    arms = [sample, a2, trial]
    require(select(arms) == HISTORICAL, "unstable A/A leaked into stable set")
    key = HISTORICAL[0]
    for i, arm in enumerate(arms):
        row = arm[key]
        step = 1 if i == 1 else 2
        events = [dict(token_ids=[])]
        for start in range(0, 512, step):
            events.append(dict(received_ns=start+1, response_id=str(i),
                               token_ids=row["output_token_ids"][start:start+step]))
        row.update(events=events, response_id=str(i), submit_ns=0, done_ns=513)
    order = dict(submit_order=gate.KEYS[2:], first_token_order=gate.KEYS[2:][::-1])
    record = explain(key, arms, [order]*3, {"request-31": 256})
    a, b = record["events"]["A1"], record["events"]["A2"]
    require(record["position"] == 22 and record["ids"] == [21, 21, 9999]
            and (a["event"], a["width"], a["offset"]) == (12, 2, 2)
            and (b["event"], b["width"], b["offset"]) == (23, 1, 1)
            and a["submit_rank"] == 1 and a["first_token_rank"] == 32
            and not record["directly_reused_rows"], "incorrect divergent event")
    row = trial[key]
    for field, corrupt in (("token_ids", [9]), ("received_ns", -1), ("response_id", "bad")):
        bad = list(row["events"])
        bad[11] = {**bad[11], field: corrupt}
        try:
            event_at(dict(row, events=bad), 22)
        except ValueError:
            continue
        raise AssertionError("corrupt event accepted")
    print("PASS: stable A/A selection, event offsets, order, hit exclusion, token/time/identity corruption")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "candidate", "inputs", "tools"):
        parser.add_argument(name, type=Path)
    try:
        report = evaluate(**vars(parser.parse_args()))
    except (OSError, KeyError, TypeError, IndexError, ValueError, StopIteration, AssertionError) as exc:
        print(json.dumps({"invalid_evidence": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    return 0 if all(n == 34 for n in report["matching_streams"].values()) else 2


if __name__ == "__main__":
    sys.exit(main())

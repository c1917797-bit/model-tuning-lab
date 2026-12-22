"""Audit complete pre-divergence request paths on the sealed S27 pair.

Positions are one based, slots zero based. Compare by logical position, not
wall time. No IDs, prompt hashes, or tensor contents leave the source host.
"""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE = "128d188fa25b7a80745b5c81a8b82a8eb45fa8c79fefd77cf5b98147fa87960f"
PROOF = "b45228b0c76ee61c52f67330c58b372c6b60abf4eb1e1ac42f99c6e2241a8910"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def projection(frame, event, position):
    """Separate the local request, surrounding shapes and peer identities."""
    bonus = int(event.role == "bonus")
    step, slot = event.step, event.slot
    check(step >= 1 and 0 <= slot < len(frame), "event clock")
    _, start, span, drafts = frame[slot]
    off = sum(r[2] for r in frame[:slot])
    total = sum(r[2] for r in frame)
    check((start, span, off, len(frame), total) ==
          (event.start, event.length, event.offset, event.width, event.rows), "layout")
    check((start + span == 32768 and event.role == "prefill") if position == 1
          else (start == 32768 + position - 2 - bonus and bonus <= drafts
                and span == 1 + drafts and event.role != "prefill"), "position")
    query = off + (span - 1 if position == 1 else bonus)
    score = slot + sum(x[3] for x in frame[:slot]) + bonus
    return dict(local=(start, span, slot, off, query, score, len(frame), total, event.mixed),
                shape=tuple(tuple(r[1:]) for r in frame),
                peers=tuple(r[0] for r in frame), proposal=event.draft,
                decision=(event.role, event.accepted))


def trace(pair, layouts, key, stop):
    check(len(pair) == len(layouts) == 2 and 1 <= stop <= 512, "scope")
    first = {}
    counts = {}
    last = []
    for pos in range(1, stop + 1):
        events = [ev[pos - 1] for ev in pair]
        frames = [arm[e.step - 1] for e, arm in zip(events, layouts)]
        marks = [projection(f, e, pos) for f, e in zip(frames, events)]
        check(all(f[e.slot][0] == key for f, e in zip(frames, events)), "request")
        a, b = marks
        last = [field for field in a if a[field] != b[field]]
        for k in last:
            counts[k] = counts.get(k, 0) + 1
            if k not in first:
                record = dict(position=pos, steps=[ev.step for ev in events])
                if k == "local":
                    record["fields"] = [s for s, x, y in zip(
                        ("start","span","slot","offset","query","score","requests","rows","mixed"),
                        a[k], b[k]) if x != y]
                    record["values"] = [m[k] for m in marks]
                first[k] = record
    return dict(through=stop, first=first, differing_positions=counts, at_end=last)


def run(helpers):
    folder = helpers.parent / "tw53-early.sitHEOnJ"
    path = folder / "early53.py"
    check(not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE,
          "S53 reader")
    import early53 as e
    check(Path(e.__file__).resolve() == path, "reader path")
    proof = json.loads(e.pinned(folder / "result.json", PROOF))
    check(json.loads(json.dumps(e.reopen(helpers))) == proof, "independent reconstruction")
    import q32native27 as q
    contexts = []
    arms = []
    for role, (name, _, _, audit_pin) in e.BINDINGS.items():
        ctx, (report, arm, _) = q.reopen(helpers, helpers.parent.parent / name, role)
        file = helpers.parent / "tw19wd" / (name.split(".")[0] + "-audit.json")
        check(json.loads(e.pinned(file, audit_pin))[role] == json.loads(json.dumps(report)),
              "source changed")
        contexts.append(ctx)
        arms.append(arm)
    check(contexts[0].prompts == contexts[1].prompts, "inputs")
    records = []
    for i, row in enumerate(proof["requests"], 2):
        check(row["request"] == e.NAMES[i], "map")
        ids = [arm["rows"][i]["ids"] for arm in arms]
        stop = next((p for p, (x, y) in enumerate(zip(*ids), 1) if x != y), None)
        check(stop == (row["output"] or {}).get("position"), "drift")
        first = row["prefill"]["first_difference"]
        seq = trace([arm["events"][i] for arm in arms], [arm["layout"] for arm in arms],
                    q.OBS.token_hash(contexts[0].prompts[i]), stop or 512)
        records.append(dict(request=e.NAMES[i], output_first=stop, **seq,
                            same_cuts=first["first_different_block"] is None,
                            same_prefill_geometry=all(x is None for x in first.values())))
    mismatches = [r for r in records if r["output_first"] is not None]
    def prior(r, field):
        return r["first"].get(field, {}).get("position", 513) < r["through"]
    return dict(source=SOURCE, source_result=PROOF, owners=proof["owners"], records=records,
                mismatched=len(mismatches), matched=len(records)-len(mismatches),
                before_first_output_difference={k:sum(prior(r,k) for r in mismatches)
                    for k in ("local","shape","peers","proposal","decision")},
                at_first_output_same_local=sum("local" not in r["at_end"] for r in mismatches),
                scope="Only the committed events through the first different output inclusive. "
                      "Peer metadata, not KV states or hidden values. A bonus is a second position.",
                causal_attribution=False, numerical_gate_passed=False, formal=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--helpers", type=Path, required=True)
    print(json.dumps(run(cli.parse_args().helpers.absolute()), sort_keys=True, allow_nan=False))

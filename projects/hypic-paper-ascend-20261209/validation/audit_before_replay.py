"""Identify output differences already present before the first graph launch."""
import json
from pathlib import Path
import sys

import audit_decode_replay as replay
import audit_hypic_34 as gate


def before(root, result):
    count = result["candidate_http"]["pure_bs32_ticks"]
    frames = [json.loads(s) for s in (root/"trace"/"rank-0.jsonl").read_text().splitlines()]
    full = [f for f in frames if len(f["rows"]) == 32 and
            all(r["length"] == 2 and r["drafts"] == 1 for r in f["rows"])]
    gate.require(len(full) == count and count >= 5, "incomplete frame mapping")
    first = full[4]
    prior = {r["key"]: r["done"] for r in first["rows"]}
    gate.require(sorted(prior) == sorted(gate.KEYS[2:]), "request map")
    diffs = result["comparison"]["mismatches"]
    evidence = [dict(key=r["key"], first_position=r["position"], already_sampled=prior[r["key"]])
                for r in diffs if r["key"] in prior and r["position"] <= prior[r["key"]]]
    return dict(first_replay_frame=first["step"], differences=len(diffs),
                before_first_replay=evidence, pre_activation_count=len(evidence),
                unresolved_count=len(diffs)-len(evidence), formal_accepted=False)


if __name__ == "__main__":
    paths = list(map(Path, sys.argv[1:]))
    result = replay.audit(*paths)
    print(json.dumps(before(gate.locate(paths[1]), result), indent=2))

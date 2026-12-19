"""Separate identical-transport A/A instability from corroborating token witnesses."""
import argparse
from collections import Counter
import json
from pathlib import Path

import fan21
import free21_witness as evidence
import free_compare as fc
from q64_audit import check, digest, read

FAN = ("tw21-fan1.xIMahTYH", "tw21-fan2.rZuL3FW6")
PAIR = "e951a0ad59e96d4630b00a728511ad26d6a834269fb12cef7b1e643e71080af4"


def summarize(runs, candidate):
    check(set(runs) == {"A1", "A2", "F1", "F2"}, "four native references")
    all_arms = [*runs.values(), candidate]
    check(all(len(x) == 34 for x in all_arms) and list(runs) == ["A1","A2","F1","F2"], "stream order or count")
    variations = Counter()
    witnesses = Counter()
    examples = []
    stable_keys = []
    for i, key in enumerate(fc.KEYS):
        check(len({(v[i]["request"], v[i]["cached"]) for v in all_arms}) == 1
              and all(len(v[i]["ids"]) == 512 for v in all_arms), "request drift")
        if i < 2:
            continue
        a, b, x, y, z = [v[i]["ids"] for v in all_arms]
        stable = len({tuple(seq) for seq in (a,b,x,y)}) == 1
        if stable:
            stable_keys.append(key)
        variations["same_across_four"] += int(stable)
        variations["A1_A2_exact"] += int(a == b)
        variations["F1_F2_exact"] += int(x == y)
        variations["diverged_in_both_pairs"] += int(a != b and x != y)
        variations["candidate_within_four"] += int(z in (a,b,x,y))
        variations["candidate_diff_despite_stable"] += int(stable and z != a)
        if z == a:
            continue
        ref = [name for name, rows in runs.items() if name != "A1" and
               evidence.classify(a, z, rows[i]["ids"]) == "same_as_ALT"]
        level = "original_A2" if "A2" in ref else "preconnect_only" if ref else "unwitnessed"
        witnesses[level] += 1
        examples.append(dict(key=key, first=fc.first_diff(a,z), witnessed_by=ref,
                             stable_across_four=stable))
    return dict(observed=variations, first_token_witnesses=witnesses, stable_keys=stable_keys,
                candidate_mismatch_count=len(examples), differences=examples,
                common_transport_across_pairs=False, causal_attribution=False,
                numerical_gate_passed=False, formal_performance=False)


def replay(helpers):
    historical = evidence.replay(helpers, None)
    ctx = fan21.setup(helpers)
    f = [fan21.inspect(ctx, ctx.scope/k) for k in FAN]
    previous = helpers.parent/"tw19wd"/"tw21-fan-pair.json"
    check(digest(previous) == PAIR and json.loads(json.dumps(fan21.pair(*f))) == read(previous)["pair"],
          "preconnect comparison drift")
    arms = {role:fc.load(ctx.scope/name,role)["rows"]
            for role,(name,_,_) in evidence.NATIVE.items()}
    arms.update(F1=f[0]["rows"],F2=f[1]["rows"])
    choices = evidence.streams(ctx,ctx.scope/evidence.ALT_OWNER/"candidate")
    check(all(evidence.signature(arms[role]) == historical["sse_set_sha256"][role]
              for role in evidence.NATIVE) and
          evidence.signature(choices) == historical["sse_set_sha256"]["ALT"],"SSE drift")
    hashes = {k:evidence.signature(v) for k,v in arms.items()}
    check(len(set(hashes.values())) == 4,"duplicate reference")
    out = summarize(arms, choices)
    check(out["observed"]["F1_F2_exact"] == read(previous)["pair"]["measured_exact"]
          and out["candidate_mismatch_count"] == historical["strict_mismatch_count"],
          "historical verdict changed")
    return dict(out, native_sse=hashes, candidate=evidence.ALT_OWNER,
                preconnected_owners=FAN, preconnected_pair=PAIR, output_token_base=1)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("helpers",type=Path)
    print(json.dumps(replay(p.parse_args().helpers.resolve(strict=True)),sort_keys=True))

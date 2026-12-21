"""Offline Q64 three-service witness, using geom64_27.py arguments with --ordered.

A and C are independently admitted native and patched services. R is native
with API ordering from C. Compare by request and absolute logical position.
Report no tokens, model-value hashes or prompt data. Exit 2 retains a failed
ordered diagnostic. Exit 0 never qualifies free scheduling or performance.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import geom64_27 as g
from geom64_27 import z, n, p, check

GEO = "7371e986b5e7ee17f0c74ba33e8a7bd5b877e216ac28e2c57b6b309e43e6e26c"
KEYS = tuple(z.OBS.fc.KEYS[2:])
ANCHORS = p.fx.ANCHORS23
PAIRS = ("AC", "AR", "RC")
PLACEMENT = ("step", "slot", "row", "start", "q", "total")


def same_place(a, b):
    return all(a[k] == b[k] for k in PLACEMENT)


def signatures(loc, ref):
    """Distinguish a no-padding hypothesis from observed native geometry."""
    check(loc["split"] and not ref["split"], "split C and native R required")
    no_pad = p.signature({"length": loc["total"], "local": loc["row"]})
    actual = p.signature(loc)
    matched = same_place(loc, ref)
    return dict(split=actual, unpadded=no_pad, matches_unpadded=actual == no_pad,
                R_padding=ref["length"] - ref["total"] if matched else None,
                matches_R=(actual == p.signature(ref)) if matched else None)


def outputs(rows):
    check(len({x["request"] for x in rows.values()}) == 1 and
          all(len(x["ids"]) == 512 for x in rows.values()), "different request or short SSE")
    first = {u+v: z.OBS.fc.first_diff(rows[u]["ids"], rows[v]["ids"]) for u,v in PAIRS}
    ac, ar, rc = (first[k] is None for k in PAIRS)
    group = ("all_equal" if ac and ar else "A_differs_R_equals_C" if rc
             else "C_differs_A_equals_R" if ar else "R_differs_A_equals_C" if ac
             else "all_distinct")
    return dict(first_output_difference=first, sequence_group=group)


def compare(arms, replay):
    check(set(arms) == {"A", "C", "R"} and len(KEYS) == 32 and
          len(ANCHORS) == 12 and tuple(sorted(set(ANCHORS))) == ANCHORS and
          ANCHORS[0] == 0 and ANCHORS[-1] == 65535, "scope")
    all_keys = z.OBS.fc.KEYS
    grid = {(k,pos) for k in all_keys for pos in ANCHORS}
    check(all(set(anchors) == grid and len(arm["rows"]) == 34
              for arm,_,anchors in arms.values()), "incomplete projection grid")
    gates = replay["gates"]
    check(gates and all(type(v) is bool for v in gates.values()) and
          replay["replay_exact"] is all(gates.values()), "replay verdict")
    counts, groups, k64, data = Counter(), Counter(), Counter(), {}
    pairs = {k: Counter() for k in PAIRS}
    focus = None
    for i, key in enumerate(KEYS, 2):
        result = outputs({u: arm["rows"][i] for u,(arm,_,_) in arms.items()})
        data[key] = result
        groups[result["sequence_group"]] += 1
        ar_positions = {k: [] for k in PAIRS}
        first = {}
        for pos in ANCHORS:
            event = {u: frames[key,pos] for u,(_,_,frames) in arms.items()}
            check(all(len(x["inputs"]) == len(x["local_sums"]) == 4 for x in event.values()),
                  "rank coverage")
            loc = {u:x["loc"] for u,x in event.items()}
            delta = {}
            for u, v in PAIRS:
                row = p.contrast(event[u], event[v])
                label = row["first_observed"]
                delta[u+v] = label
                pairs[u+v].update({label: 1, "same_input": row["same_input"],
                                   "same_local": row["same_local"], "same_reduced": row["same_reduced"],
                                   "same_placement": same_place(loc[u], loc[v])})
                if label != "equal":
                    first.setdefault(u+v, dict(position=pos, stage=label))
                if label == "all_reduce":
                    ar_positions[u+v].append(pos)
            counts["anchors"] += 1
            if delta["AC"] == delta["AR"] == "all_reduce":
                counts["joint_AR_change"] += 1
                if delta["RC"] == "equal":
                    counts["joint_AR_change_equal_RC"] += 1
                    counts["joint_AR_change_equal_RC_at_zero"] += int(pos == 0)
            if loc["C"]["split"]:
                sig = signatures(loc["C"],loc["R"])
                k64.update({"split":1, "unpadded_match":sig["matches_unpadded"],
                            "observed_R_same_placement":sig["matches_R"] is not None,
                            "observed_R_match":sig["matches_R"] is True,
                            "observed_R_padded":sig["R_padding"] not in (0,None)})
            if key == z.KEY and pos == 0:
                focus = dict(position=pos, stages=delta, placement=loc,
                             conditional_k64={u:p.signature(v) for u,v in loc.items()},
                             C_split_check=sig if loc["C"]["split"] else None)
        result["first_changed_anchor"] = {k:first.get(k) for k in PAIRS}
        result["all_reduce_after_equal_inputs_and_local"] = ar_positions
        result["same_nonempty_AR_positions"] = bool(ar_positions["AC"] and
                                                   ar_positions["AC"] == ar_positions["AR"])
        counts["requests_same_nonempty_AR_positions"] += int(result["same_nonempty_AR_positions"])
    check(counts["anchors"] == 384 and k64["split"] > 0 and focus is not None, "measured coverage")
    for pair in PAIRS:
        pairs[pair]["exact_sequences"] = sum(row["first_output_difference"][pair] is None
                                             for row in data.values())
    counts["native_sequence_counterexamples"] = 32 - pairs["AR"]["exact_sequences"]
    counts["replay_sequence_differences"] = 32 - pairs["RC"]["exact_sequences"]
    return dict(counts=counts, pairs=pairs, sequence_groups=groups, conditional_k64=k64,
                focus_zero=focus, requests=data, replay_gates=gates, replay_exact=replay["replay_exact"],
                layer=0, input_position_base=0, output_position_base=1, measured_only=True,
                sparse_anchors_only=True, unpadded_is_hypothesis=True, causal_attribution=False,
                numerical_gate_passed=False, formal=False, formal_performance=False)


def audit(o):
    for mod in (g, z, n):
        path = z.HERE / (mod.__name__+".py")
        check(Path(mod.__file__).resolve() == path and
              z.digest(path) == (GEO if mod is g else g.PINS[path.name]), "source drift")
    check(len({o.control,o.candidate,o.ordered}) == 3, "owner identity")
    ctx, receipts = z.setup(o.helpers, o.frozen, o.coverage_pin)
    a = z.inspect(ctx, o.control, "Aobs", receipts)
    native, c = n.prepare(ctx, o.candidate, receipts)
    r = n.inspect(native, o.ordered)
    for obs in (a, c, r):
        g.geometry(obs)
    replay = n.compare(native, c, r)
    out = compare(dict(A=a[0],C=c[0],R=r[0]), replay)
    # probe23.compare requires Aobs/Bobs. Both native services really are Aobs.
    # Reopen their distinct service identities without relabeling either arm.
    check(a[0][1]["role"] == r[0][1]["role"] == "Aobs", "native pair roles")
    raw = z.OBS.comparison(a[0][0],r[0][0],True)
    verified = n.legacy.all_rows(a[0][2],r[0][2])["by_candidate_path"]["measured_native"]
    ar = out["pairs"]["AR"]
    check(raw["measured_exact"] == ar["exact_sequences"] and verified["total"] == 384 and
          all(verified[x] == ar[y] for x,y in (("same_input","same_input"),
              ("same_before","same_local"), ("same_after","same_reduced"),
              ("same_placement","same_placement"))), "two-native comparison drift")
    for key, control, candidate in (("AC",a,c), ("RC",r,c)):
        original = p.compare(control[0],candidate[0])
        observed = out["pairs"][key]
        check(original["full"]["measured_exact"] == observed["exact_sequences"]
              and all(original["projection"]["measured_anchor_counts"].get(label,0)
                      == observed[label] for label in ("equal","input","local_projection","all_reduce")),
              "pair comparison drift")
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("helpers","frozen","control","candidate","ordered"):
        cli.add_argument("--"+name, type=lambda s:Path(s).resolve(strict=True), required=True)
    cli.add_argument("--coverage-pin", required=True)
    report = audit(cli.parse_args())
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    if not report["replay_exact"]:
        raise SystemExit(2)

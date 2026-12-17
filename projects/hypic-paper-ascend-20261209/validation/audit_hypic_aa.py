"""Separate service nondeterminism from plugin attribution, without relaxing exact IDs."""
import argparse
import json
from pathlib import Path

import audit_hypic_34 as gate


def order(rows):
    measured = {k: v for k,v in rows.items() if k.startswith("request-")}
    sent = sorted(measured, key=lambda k: measured[k]["submit_ns"])
    first = sorted(measured, key=lambda k: measured[k]["submit_ns"] + measured[k]["ttft_ns"])
    return dict(submit_order=sent, first_token_order=first,
                submit_spread_ms=(measured[sent[-1]]["submit_ns"]-measured[sent[0]]["submit_ns"])/1e6)


def evaluate(first, second, candidate, inputs, tools):
    prompts = gate.freeze(inputs)
    reader = gate.load_reader(tools)
    arms = [gate.locate(d) for d in (first,second,candidate)]
    gate.require(len({d.resolve() for d in arms})==3,"distinct runs required")
    identities = [gate.sha((r/"RUNTIME_IDENTITY.json").read_bytes()) for r in arms]
    gate.require(len(set(identities)) == 1, "runtime identity")
    observed = [gate.audit_arm(d,prompts,reader,i<2) for i,d in enumerate(arms)]
    gate.require(observed[0][1] == observed[1][1] == observed[2][1], "server arguments")
    for d in arms[:2]:
        plan = gate.read(d/"ENTRY_PLAN.json")
        gate.require(not plan["candidate_installed"] and not (d/"workers").exists(), "control isolation")
    batches = [r[0] for r in observed]
    for key in prompts:
        gate.require(len({r[key]["submit_ns"] for r in batches})==3,"duplicate clock")
    checks = {}
    ordering = [order(r) for r in batches]
    for name,i,j in [("A1_A2",0,1),("A1_B",0,2),("A2_B",1,2)]:
        check = gate.compare(batches[i],batches[j])
        check["same_first_token_rank"] = sum(x == y for x,y in zip(
            ordering[i]["first_token_order"],ordering[j]["first_token_order"]))
        checks[name] = check
    same = {k for k in prompts if batches[0][k]["output_token_ids"]==batches[1][k]["output_token_ids"]}
    return dict(runtime_sha256=identities[0], runs=[d.parent.name for d in arms],
                metrics=[r[2] for r in observed], order=ordering, comparisons=checks,
                different_from_both_among_AA_matches=sorted(
                    k for k in same if batches[2][k]["output_token_ids"]!=batches[0][k]["output_token_ids"]),
                formal_accepted=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("first","second","candidate","inputs","tools"):
        parser.add_argument(key,type=Path)
    result=evaluate(**vars(parser.parse_args()))
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if all(r["full_token_match"] for r in result["comparisons"].values()) else 2)

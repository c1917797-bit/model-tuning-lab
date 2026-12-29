"""Publish a derived, non-promoting experience candidate to the local review inbox."""
import argparse
import datetime
import json
from pathlib import Path
import re
import statistics
import yaml

from switch_loop import ROOT, load, observe
from switch_release import verify, check
from switch_trial import digest


def build(case, plan, paths):
    mode = case["mode"]
    check(mode in ("projection", "engine"), "use native evidence only")
    check(len(paths) == (2 if mode == "engine" else 1), "wrong receipt count")
    records, hashes, durations = [], [], []
    for path in paths:
        row = load(path)
        proof = load(path.with_name(path.stem+"-proof.json"))
        cards = [2,3,4,5] if mode == "engine" else [row["source"]["environment"]["physical"]]
        verify(proof, path, cards)
        records.append(row)
        hashes.append(proof["receipt_sha256"])
        def dt(key):
            return datetime.datetime.fromisoformat(proof[key].replace("Z","+00:00"))
        durations.append((dt("ended_target_clock")-dt("started_target_clock")).total_seconds())
    outcome = observe(case, plan, dict(zip(("source","target"),records)) if mode == "engine"
                      else records[0])
    rows = outcome["feedback"]
    if mode == "engine":
        complete = outcome["complete"]
        passed = complete and all(r["route"] == "canary" for r in rows)
        outcome["load_seconds"] = [rec["load_seconds"] for rec in records]
        outcome["software"] = records[0]["versions"]
        outcome["paired_medians_s"] = {}
        for rec in records:
            times = []
            for arm in rec["arms"]:
                width = arm["width"]
                def median(k):
                    return statistics.median(pair[str(k)]["seconds"] for pair in arm["samples"])
                times.append(dict(batch=width, control=median(1), treatment=median(width),
                                  output_tokens=arm["warmup"][0]["tokens"],
                                  correct=arm["warmup"][0]["correct"], matched=arm["accepted"]))
            outcome["paired_medians_s"][rec["side"]] = times
        outcome["batch_choices"] = [a["width"] for a in records[1]["arms"]]
        reason = "Eight short prompts only. Grouped wall time includes generate call overhead."
    else:
        complete = bool(rows) and all(r["byte_match"] for r in rows)
        passed = complete and all(r["decision"] == "screen_pass" and
                                  r["migration"]["route"] == "canary" for r in rows)
        reason = "BF16 K/V projection only. Never infer service performance."
    if not complete:
        reason += " Output or correctness gate failed. Do not reuse as a positive."
    elif not passed:
        reason += " Performance or transfer check failed. Review before reuse."
    else:
        reason += " Screening completed. General utility and quality remain unverified."
    return dict(schema="model-tuning-experiment/v1",status="completed",
                decision="inconclusive" if passed else "rejected",
                scope=outcome["scope"],owner="model-tuning-lab",
                objective=case["task"],environment=dict(source=plan["source"],target=plan["target"],
                physical=cards), protocol=dict(plan_sha256=digest(plan), mode=mode,
                warmup=1 if mode == "engine" else 3,
                repetitions=4 if mode == "engine" else 8,
                primary_metric="within-model ratio of control and treatment median wall time",
                correctness_guardrails=["check every token and reference" if mode == "engine"
                                        else "require BF16 bit equality in all slots"],
                budget=case["budget"], scripts=plan["scripts"]),
                artifacts=["sha256:"+h for h in hashes],results=outcome,
                reservation_seconds=durations,decision_reason=reason,
                next_loop="Review paired evidence and independent quality before changing policy.",
                rollback=dict(command="Native MAIN one-shot owner exited",verified=True))


def write_new(record, key, root):
    check(re.fullmatch(r"exp-[0-9]{8}-[a-z0-9-]+",key),"invalid experiment ID")
    for path in root.glob("exp-*.yaml"):
        prior = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if any(h.split(":")[-1] in json.dumps(prior.get("artifacts"))
               for h in record["artifacts"]):
            raise ValueError("receipt already registered")
    with (root/(key+".yaml")).open("x", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(dict(id=key, **record), f, sort_keys=False, allow_unicode=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case")
    cli.add_argument("plan")
    cli.add_argument("receipts", nargs="+", type=Path)
    cli.add_argument("--register", help="explicit local exp-YYYYMMDD-slug, never edits a prior record")
    a = cli.parse_args()
    item = build(load(a.case), load(a.plan), a.receipts)
    if a.register:
        write_new(item,a.register,ROOT/".agents"/"experiments")
    print(json.dumps(item,ensure_ascii=False,indent=2,allow_nan=False))

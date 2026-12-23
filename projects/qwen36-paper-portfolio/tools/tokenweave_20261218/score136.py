"""Read the new C32 wave on yyp, using the original S57 decoder and protected grader."""
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

import quality136 as q
import score57 as audit
from smoke57 import need, pin
import smoke57 as s

STAGE = "tw136-qual.c49QN4Db"
LAUNCH = "b431750d20c3caac6df5d72d46c8053cddace8ea17eefcc99c7032adb86515bf"
WAVE = "1fe8da1cf80aee5419c2ebc5c545a548270de2095407047572db588d26d1c57f"


def checked(d, t, arm):
    stage = d/STAGE
    manifest = pin(stage/"launch.sha256", LAUNCH)
    files = {path: h for h, path in (line.split() for line in manifest.decode().splitlines())}
    for path, h in files.items():
        pin(stage/path, h)
    for mod in (q, s, audit, audit.h):
        path = Path(mod.__file__).resolve()
        pin(path, files[path.name])
    need(t.wave == s.FROZEN == WAVE and arm in s.ROLES, "wrong arm or wave")
    owners = list(d.parent.glob("tw136-q1"+arm.lower()+".*"))
    need(len(owners) == 1, "unique owner")
    owner = owners[0]
    t.q.audit.check_list(owner, stage/(owner.name+".evidence"), full=True)
    plan, stats, rows = s.reopen(t, arm, owner)
    receipt = json.loads((stage/(arm+".json")).read_bytes())
    need(receipt == dict(arm=arm, output=stats["output_tokens"], count=32, inflight=32,
                         score_cases=6, wave=WAVE, formal=False), "wire audit")
    return owner, plan, stats, rows


def collect(d, arm):
    t = q.setup(d)
    with q.wave(t):
        result = checked(d, t, arm)
        # Reuse the intact S57 protected scorer with this verified stage
        # and wave. Decoder and coverage subprocesses import pristine S57.
        with patch.object(audit, "STAGE", STAGE), patch.object(s, "setup", return_value=t), \
                patch.object(audit, "checked_owner", return_value=result):
            return audit.collect(d, arm)


def compare(a, b):
    for arm, rec in (("A", a), ("B", b)):
        need(rec["wave"] == WAVE and rec["arm"] == arm and rec["requests"] == 32
             and rec["owner"].startswith("tw136-q1"+arm.lower()+".")
             and rec["score_cases"] == len(rec["scored"]) == 6
             and tuple(i["ordinal"] for i in rec["scored"]) == q.ORDINALS
             and all(i["task"] == task and type(i["correct"]) is bool for i, task in
                     zip(rec["scored"], (k for k in s.SCORED for _ in range(2)), strict=True)),
             "owner or sample mismatch")
    hits = b["hits"]
    need(a["hits"] is None and hits["resident"] == 692 and hits["ranks"] == 4, "rank binding")
    tasks = {}
    for task in s.SCORED:
        pairs = [(x, y) for x, y in zip(a["scored"], b["scored"], strict=True) if x["task"] == task]
        lost = [x["ordinal"] for x, y in pairs if x["correct"] and not y["correct"]]
        left, right = (sum(r["correct"] for r in col) for col in zip(*pairs))
        tasks[task] = dict(correct=[left, right], n=2, loss_pp=50*(left-right),
                           relative_loss_pct=100*(left-right)/left if left else None,
                           right_to_wrong=lost, non_regression=right >= left and not lost)
    return dict(tasks=tasks, projection_observed=hits["first_projection_rows"] is not None,
                direct_observed=hits["vtc_direct_calls"] > 0, formal=False, lossless=False,
                smoke_only=True, full=False, scored_case_path_attribution=False,
                all_tasks_preserved=all(x["non_regression"] for x in tasks.values()))


def wire(d):
    t = q.setup(d)
    sides = {}
    with q.wave(t):
        for arm in s.ROLES:
            _, _, _, rows = checked(d, t, arm)
            sides[arm] = [t.wire.planner.S.completion(row["record"], i["task"],
                          {"id": i["id"], "prompt_token_ids": body["prompt"]}, body["model"])
                          for (i, body), row in zip(t.batch[0], rows, strict=True)]
    m = t.f.json_file(t.f.READY)
    gold = t.f.gold_sources(m)
    post = t.wire.planner.S.S
    need(t.f.ref(post.__file__) == m["sources"]["postprocess"], "grading source")
    summaries = {}
    for arm, responses in sides.items():
        missing = 0
        for (i, _), (_, text, _) in zip(t.batch[0], responses, strict=True):
            if i["score_frozen_smoke"] and i["task"] == "MMLU":
                missing += t.f.grade(i, text, gold, post)["prediction"] is None
        summaries[arm] = dict(mmlu_no_leading_option=missing,
                              finish=dict(Counter(x[2]["finish_reason"] for x in responses)))
    eq = [x[0] == y[0] for x, y in zip(sides["A"], sides["B"], strict=True)]
    exact = {k: sum(ok for ok, (i, _) in zip(eq, t.batch[0], strict=True)
                    if i["score_frozen_smoke"] and i["task"] == k) for k in s.SCORED}
    return dict(arms=summaries, exact_wave=sum(eq), exact_scored=exact, lossless=False, formal=False)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "compare":
        out = compare(*(json.loads(Path(arg).read_bytes()) for arg in sys.argv[2:4]))
    else:
        d = Path(sys.argv[2]).resolve(strict=True)
        need(action in ("collect", "wire"), "command")
        out = wire(d) if action == "wire" else collect(d, sys.argv[3])
    print(json.dumps(out, sort_keys=True, allow_nan=False))

"""Re-score all seven S308 free rc2 shards, never extrapolate to full MMLU.

Keep the installed native, 0.2.0 and 0.2.2rc2 deployments separate. No
request content, labels, response text or token identities are exported.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import gold352 as gold
import proof310
from proof310 import answers, read, need
import review308 as rc
from capacity223 import FINAL, OLD, STAGES, manifest
from q64_audit import check_list, digest
from roll187 import interval, packet_hash

SUMMARY = "bfc8ca86e38d1d023dba95c0fecd471d5357e96bcca0525a7ae1f12c4db50d65"
RULES = {"frozen": 0, "terminal": 1, "literal": 3}


def judgement(answer, expected, prompt, post, record=None):
    ids, text, finish, _ = answer
    if record is None:
        _, label, _ = expected
        first = post.mmlu_grade(text, label)["prediction"]
        final = gold.mmlu159.strict_line(text) if finish == "stop" else None
        record = dict(missing=first is None, correct=first == label, finish=finish,
                      last=None if final is None else final == label,
                      text=sha256(text.encode()).hexdigest())
    else:
        need(packet_hash(ids) == record["ids"] and len(ids) == record["length"], "bound tokens")
    scored = dict(record, **gold.pair186.describe(text, record))
    choice = dict(text=text, finish_reason=finish, prompt_token_ids=prompt)
    return gold.regrade(scored, expected, prompt, choice, post)


def changes(before, after):
    return dict(recovered=sorted(before-after), retained_loss=sorted(before & after),
                introduced=sorted(after-before))


def summary(rows, verbose=False):
    # Rows are (ordinal, three independent grades, old differs, rc2 differs, D reproduced).
    need(rows and len(set(t[0] for t in rows)) == len(rows), "ordinal coverage")
    old_diff = {t[0] for t in rows if t[2]}
    diff = {t[0] for t in rows if t[3]}
    verified = {t[0] for t in rows if t[4]}
    need(diff == verified, "uncovered rc2 differences")
    deltas = changes(old_diff, diff)
    if not verbose:
        deltas = {key: len(ids) for key, ids in deltas.items()}
    result = dict(count=len(rows), exact_vs_A=[len(rows)-len(old_diff), len(rows)-len(diff)],
                  token_change_sets=deltas, rc2_differences_reproduced=len(verified), scores={})
    for name, pos in RULES.items():
        scores = {j: tuple(v.grades[pos] for v in obs) for j, obs, *_ in rows}
        correct = [{j for j, labels in scores.items() if labels[i] == "correct"} for i in range(3)]
        a, b, c = correct
        need((a ^ b) <= old_diff and (a ^ c) <= diff, "changed score with identical response")
        old, lost = a-b, a-c
        details = changes(old, lost)
        # A-only comparisons hide losses where the shipped plugin improved on A.
        details.update(old_to_rc2_lost=sorted(b-c), old_to_rc2_gained=sorted(c-b),
                       prior_wins_removed=sorted((b-a)-c))
        details.update(correct=list(map(len, correct)),
                       parsed=[sum(v[i] != "unknown" for v in scores.values()) for i in range(3)],
                       old_lost=sorted(old), rc2_lost=sorted(lost),
                       old_gain=sorted(b-a), rc2_gain=sorted(c-a),
                       rc2_losses_reproduced=sorted(lost & verified))
        for arm, losses, i in (("old", old, 1), ("rc2", lost, 2)):
            for kind in ("wrong", "unknown", "length"):
                details[arm+"_"+kind] = sorted(
                    j for j, obs, *_ in rows if j in losses and
                    ("length" if obs[i].identity[1] == "length" else scores[j][i]) == kind)
        result["scores"][name] = details
    return result


def sources(l, ref, rec):
    k, i = str(rec["profile"]), rec["index"]
    old = l.parent/OLD
    job = (l/"tw200-fill.Sf0MITCl" if i < 20 else old/"tw180-release.PXYluumt"
           if i <= 95 else l/"tw195-resume.4gXHL2fW")
    part = job/k/f"part-{i:03d}"
    a, b = [read(part/(arm+".score.json")) for arm in "AB"]
    need(ref["indices"] == list(STAGES) and manifest(part, [a["owner"], b["owner"]]) ==
         ref["receipts"][STAGES.index(i)] and a["arm"] == "A" and b["arm"] == "B"
         and b["wheel"] == gold.pair186.WHEEL, "original arms")
    left = (old if i < 20 else job.parent)/a["owner"]/"native"
    right = job.parent/b["owner"]/"candidate"
    for p in (left, right):
        check_list(p.parent, part/(p.parent.name+".evidence"), full=True)
    owner = l/rec["owner"]
    trial = owner/"candidate"
    receipt = owner/"candidate.sha256"
    need(owner.parent == l and owner.resolve(strict=True) == owner and
         digest(receipt) == rec["manifest"] and read(owner/"exit_code") == 0 and
         read(trial/"ENTRY_PLAN.json")["wheel"] == rc.WHEEL, "rc2 binding")
    check_list(owner, receipt, full=False)
    return (left, right, trial), (a["scored"], b["scored"])


def shard(l, ref, rec, keys, post, control):
    paths, scores = sources(l, ref, rec)
    lo, hi = interval(rec["index"])
    need(hi-lo == rec["count"] == len(scores[0]) == len(scores[1]), "expected size")
    packets = [sorted(d.glob("batch-*")) for d in paths]
    rows = []
    tokens = 0
    for folders in zip(*packets, strict=True):
        first = 1483 + lo + len(rows)
        need(all(p.name == f"batch-{first:05d}" for p in folders), "packet order")
        request = read(folders[0]/"REQUEST.json")
        prompts = request["prompt"]
        need(len(prompts) == min(32, hi-lo-len(rows)), "width")
        arms = [answers(p, request) for p in folders]
        for j, (prompt, a, b, c) in enumerate(zip(prompts, *arms, strict=True), first):
            pair = [s[len(rows)] for s in scores]
            need(all(v["ordinal"] == j for v in pair), "score order")
            obs = tuple(judgement(v, keys[j], prompt, post, r)
                        for v, r in zip((a, b, c), (*pair, None), strict=True))
            need((a == b) == (a[0] == b[0]) and (a == c) == (a[0] == c[0]), "response drift")
            rows.append((j, obs, a != b, a != c, j in control))
            tokens += len(c[0])
    need(len(rows) == hi-lo and tokens == rec["tokens"] and
         [t[0] for t in rows if t[3]] == rec["changed"] == sorted(control), "visible outputs")
    out = summary(rows, verbose=True)
    modes = out["scores"]
    f = modes["frozen"]
    need(out["exact_vs_A"] == [rec["original"], rec["ids"]] and
         f["correct"] == [rec[x] for x in ("native", "old", "candidate")] and
         f["rc2_lost"] == rec["lost"] and f["rc2_gain"] == rec["gained"] and
         modes["terminal"]["rc2_lost"] == rec["last_lost"] and
         f["old_lost"] == [rc.CASES[rec["profile"], rec["index"]]], "S308 mismatch")
    return rows, out


def audit(d, l, review):
    refs = read(review, FINAL)["profiles"]
    sample = read(l/"tw308-complete.BaaIhrSG/all.json", SUMMARY)
    need(sample["wheel"] == rc.WHEEL and sample["profiles"] == rc.totals(sample["services"])
         and len(sample["services"]) == len(rc.CASES), "seven rc2 shards")
    proof = proof310.audit(l)
    control = {(r["profile"], r["shard"]): set(r["first_difference_one_based"])
               for r in proof["records"]}
    keys, post = gold.catalog(d)
    deployments = {}
    for k in ("32", "64"):
        rows, stages = [], {}
        for rec in sample["services"]:
            if str(rec["profile"]) == k:
                i = rec["index"]
                data, part = shard(l, refs[k], rec, keys, post, control.get((int(k), i), set()))
                rows.extend(data)
                stages[str(i)] = part
        deployments[k] = dict(total=summary(rows), shards=stages)
    return dict(profiles=deployments, arm_order=["native", "0.2.0", "0.2.2rc2"],
                selected_by_legacy_regression=True, full_mmlu=False, formal=False, accepted=False,
                diagnostic_control_rows=proof["rows"], diagnostic_control_tokens=proof["tokens"],
                reproduced_free_rc2_differences=proof["reproduced"])


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), sort_keys=True, allow_nan=False))

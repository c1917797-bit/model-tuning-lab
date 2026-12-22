"""Locate Q64 S38 sampler divergences on the evidence host only.

From W, with D/tw19wd:W:D/tw22paper on PYTHONPATH and the original visibility,
python3 -B - "$W" B < "$F/first40.py". A reads A alone, B reads A+B, R reads
all three. Exit 2 retains any failed comparison. A alone is not a comparison.
Only the aggregate report may leave the host. No performance or KV/GDN credit.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from types import SimpleNamespace as NS

import observe38 as o
import state38 as s
from q64_audit import check, check_list, digest, read

PROOF = "cad33a1adc7b40c7c1b4847446be0dc7e97a1cfc5b1dfccaa536d476aef1f6e8"
PINS = {
    "runner/study38.sh": "c293a681db59ca1526096eb63124bbeeaf59f29c15efeeb2816e529d34ddf232",
    "tw38-statea-plan.json": "a7269a82458e42ee0a1e04f9e4545749724747ab8b6ed0e84e20a3899c574bd1",
    "observe38.py": "bf03e1fd8cb7f337f982c2c3b8432b508d1ff8b99520e5ed8318888e6428c351",
    "state38.py": "27a42eda51a97c1485c0bea3d45f8104c5cae670e332d523c0919cf50a976540",
    "tw38-lv-proof.json": PROOF,
}
FOCUS = ("request-23", "request-01")
KEYS = s.KEYS


def sealed(work, scope, phase):
    tag = "tw38-state" + phase.lower()
    owners = list(scope.glob(tag+".*"))
    check(len(owners) == 1, "expected one sealed "+phase+" owner")
    owner, = owners
    check(not owner.is_symlink() and re.fullmatch(tag+r"\.[a-zA-Z0-9_-]+", owner.name)
          and (owner/"exit_code").read_text().strip() == "0", "incomplete MAIN owner")
    audit = work/(tag+"-audit.json")
    listing = work/(owner.name+".evidence")
    exit_file = work/(tag+"-exit")
    check(all(f.is_file() and not f.is_symlink() for f in (audit, listing, exit_file)),
          "missing audit seal")
    rc = exit_file.read_text().strip()
    doc = read(audit)
    check(doc["arm"] == phase and doc["owner"] == owner.name and doc["launcher"] == PINS["observe38.py"]
          and doc["diagnostic_only"] is True and doc["formal"] is False
          and doc["free_admission"] is (phase != "R") and doc["ordered_api_only"] is (phase == "R")
          and rc in (("0",) if phase == "A" else ("0","2")), "phase or status")
    # observe38 independently checks MAIN/SHA256SUMS, HTTP, worker and sampler
    # receipts. Also verify the complete owner inventory, including the seal.
    check_list(owner, listing, full=True)
    return owner, doc, int(rc)


def reopen(work, through):
    check(through in ("A","B","R") and not work.is_symlink(), "stage or work")
    work = work.resolve(strict=True)
    check(all(not (work/k).is_symlink() and digest(work/k) == pin for k,pin in PINS.items())
          and all(Path(m.__file__).resolve() == work/(m.__name__+".py") for m in (o,s)),
          "use original S38 release and proof")
    sources = re.findall(r"^([0-9a-f]{64})  (\w+\.py)$",
                         (work/"runner/study38.sh").read_text(), re.M)
    check(len(sources) == 6 and all(not (work/k).is_symlink() and digest(work/k) == pin
                                    for pin,k in sources), "changed S38 helpers")
    ctx, receipts = (o.setup(work) if through == "A" else
                     o.setup(work, work/"tw38-lv-proof.json", PROOF))
    results = {}
    for phase in "ABR"[:"ABR".index(through)+1]:
        path, doc, rc = sealed(work, ctx.scope, phase)
        if phase == "R":
            b = results["B"]
            check(doc["source"] == b.owner.name and o.native.covered(b.live), "unbound replay")
            ordered, _, inspect = o.view(ctx, b.owner, b.live, receipts)
            live = inspect(ordered, path)
        else:
            live = o.observe(ctx, path, phase+"obs", receipts if phase == "B" else None)
        state = s.audit(path/("Bobs" if phase == "B" else "Aobs"), live[0][0])
        expected = o.summarize(live,state)
        if phase != "A":
            if phase == "B":
                a = results["A"]
                check(doc["control"] == a.owner.name, "wrong free native")
                comparison = s.compare(a.state, state)
                delta = o.joined(a.live, live)
                covered = o.native.covered(live)
            else:
                comparison = s.compare(state, b.state)
                delta = o.native.compare(ordered, b.live, live)
                covered = True  # checked above
                expected["binding"] = ordered.binding
            gates = dict(delta.get("gates", {}), **o.verdict(delta["alignment"], comparison, covered))
            check(rc == (0 if all(gates.values()) else 2), "audit exit drift")
            expected.update(state=comparison, gates=gates, prior=ctx.prior, alignment=delta["alignment"])
            if phase == "R":
                expected["replay_exact"] = all(gates.values())
        check(json.loads(json.dumps(expected,allow_nan=False)) == {k:doc[k] for k in expected},
              "sealed diagnostic disagrees with fresh audit")
        results[phase] = NS(live=live, state=state, owner=path, rc=rc)
    return results


def index(run):
    arm, first, proj = run.live[0]
    records = first["records"]
    names = {r["prompt"]:k for k,r in records.items()}
    check(len(names) == 34 and set(records) == set(KEYS), "missing requests")
    admission = list(dict.fromkeys(names[r[0]] for frame in arm["layout"] for r in frame))
    check(len(admission) == 34 and admission[:2] == KEYS[:2], "admission")
    submits = sorted(KEYS[2:],key=lambda k:arm["rows"][KEYS.index(k)]["submit"])
    return NS(arm=arm, state=run.state, records=records, proj=proj, names=names,
              admission=admission[2:], submits=submits)


def initial(a, key):
    r = a.records[key]
    frame = a.arm["layout"][r["step"]-1]
    measured = key in a.admission
    chunks = [dict(start=start, length=q, slot=slot, offset=offset, rows=n, width=w)
              for start,q,slot,offset,n,w in r["history"]]
    return dict(submit_rank=a.submits.index(key)+1 if measured else None,
                worker_rank=a.admission.index(key)+1 if measured else None,
                prefill=chunks, first_step=r["step"], score_index=r["flat"],
                score_rows=r["score_rows"], batch=[a.names[row[0]] for row in frame],
                draft_rows=sum(row[3] for row in frame), tied_top=r["margin"] == 0,
                chosen_top1=r["choice"] == r["top1"])


def anchor(a, b, key):
    # Sparse layer-0 projection samples precede the first hidden row. Never
    # infer equality of unsampled layers, prefixes or intermediate states.
    positions = sorted(p for k,p in a.proj if k == key)
    check(positions and positions[-1] == 65535 and positions == sorted(
        p for k,p in b.proj if k == key), "anchor coverage")
    for pos in positions:
        x, y = a.proj[key,pos], b.proj[key,pos]
        changed = [field for field in ("inputs","local_sums","reduced") if x[field] != y[field]]
        if changed:
            return dict(prompt_position=pos, changed=changed,
                        placement=[x["loc"],y["loc"]])
    return None


def layout(a,b,step):
    if step is None:
        return None
    def rows(x):
        return x.arm["layout"][step-1] if step <= len(x.arm["layout"]) else []
    left, right = rows(a), rows(b)
    slot = s._first(left,right)-1
    def describe(x,frame):
        if slot >= len(frame):
            return None
        prompt,start,q,n = frame[slot]
        return dict(request=x.names[prompt], start=start, length=q, drafts=n)
    return dict(step=step, slot=slot, rows=[describe(a,left),describe(b,right)])


def bonus(state, key, events, j):
    # Pair by target, even when one side rejected its draft and the other
    # emitted the bonus. The unused row is absent from the committed sequence.
    if events[j].draft is None:
        return None
    extra = state["extras"][key].get(j+1)
    if extra:
        return extra[1:3]
    check(j < 511 and events[j+1].role == "bonus" and
          events[j+1].step == events[j].step, "lost bonus")
    return state["committed"][key][j+1]


def differences(a,b):
    summary = s.compare(a.state,b.state)
    end = summary["matched_through_step"]
    earliest, by_key, aligned = {}, {}, Counter()
    numerical = {"hidden","logits","bonus_hidden","bonus_logits"}
    for i,key in enumerate(KEYS):
        le,revents = a.arm["events"][i], b.arm["events"][i]
        lv,rv = a.state["committed"][key], b.state["committed"][key]
        fields = {}
        for j,(u,v) in enumerate(zip(le,revents)):
            flags = [k for k in ("slot","draft","role","accepted","offset") if getattr(u,k)!=getattr(v,k)]
            if a.arm["rows"][i]["ids"][j] != b.arm["rows"][i]["ids"][j]:
                flags.append("output")
            for ix,label in enumerate(("hidden","logits")):
                if lv[j][ix] != rv[j][ix]:
                    flags.append(label)
            # If both bonuses were emitted the next committed position
            # already represents them. Never move a numeric first-hit earlier.
            ax,bx = (r.state["extras"][key].get(j+1) for r in (a,b))
            if ax or bx:
                x, y = bonus(a.state,key,le,j), bonus(b.state,key,revents,j)
                if x is not None and y is not None:
                    flags += ["bonus_"+k for z,k in enumerate(("hidden","logits")) if x[z]!=y[z]]
                if not ax or not bx or ax[0] != bx[0]:
                    flags.append("bonus_use")
                elif ax[3] != bx[3]:
                    flags.append("raw_decision")
            if not flags:
                continue
            matched = (u.step == v.step <= end and u.slot == v.slot and
                       u.offset == v.offset and u.draft == v.draft)
            item = dict(request=key, position=j+1, steps=[u.step,v.step], slots=[u.slot,v.slot],
                        roles=[u.role,v.role], changes=flags, aligned_history=matched)
            rank = (min(u.step,v.step), max(u.step,v.step), min(u.slot,v.slot), j, i)
            names = list(flags)
            for field in flags:
                fields.setdefault(field, j+1)
                if matched:
                    aligned[field] += 1
            if numerical.intersection(flags):
                names.append("numeric")
                if i>=2:
                    names.append("measured_numeric")
                if matched:
                    names.append("aligned_numeric")
            for name in names:
                if name not in earliest or rank < earliest[name][0]:
                    earliest[name] = rank,item
        if fields:
            by_key[key] = fields
    first = {k:v[1] for k,v in earliest.items()}
    first["layout"] = layout(a,b,summary["layout_first"])
    result = dict(first=first, per_request=by_key, sampler_exact=summary["ordered_exact"],
                  committed_exact=summary["committed_exact"], unused_bonus_exact=summary["bonus_exact"],
                  aligned_through_step=end, aligned_committed=summary["comparable_committed"],
                  aligned_differences=dict(aligned), layout_equal=summary["same_layout"],
                  warm_exact=sum("output" not in by_key.get(k,{}) for k in KEYS[:2]),
                  measured_exact=sum("output" not in by_key.get(k,{}) for k in KEYS[2:]))
    return result


def late_context(a,b,result):
    """For drift after the first token retain the two *complete* step layouts."""
    def frame(arm,i,j):
        event = arm.arm["events"][i][j]
        reqs = arm.arm["layout"][event.step-1]
        rows = [dict(request=arm.names[k],start=p,length=q,drafts=d) for k,p,q,d in reqs]
        check(len(rows)==event.width and sum(r["length"] for r in rows)==event.rows
              and rows[event.slot]["request"]==KEYS[i], "step geometry")
        return dict(step=event.step, slot=event.slot, offset=event.offset, height=event.rows,
                    width=event.width, mixed=event.mixed, role=event.role, batch=rows)
    def geometry(x):
        return tuple(v for k,v in x.items() if k not in ("step","batch")) + (
            tuple((r["start"],r["length"],r["drafts"]) for r in x["batch"]),)
    out={}
    for i,k in enumerate(KEYS[2:],2):
        fields = result["per_request"].get(k,{})
        j = min((fields[f]-1 for f in ("hidden","logits","bonus_hidden","bonus_logits")
                 if f in fields),default=0)
        if not j:
            continue
        first={}
        for pos in range(j+1):
            u,v = frame(a,i,pos),frame(b,i,pos)
            if pos==j:
                same_draft = a.arm["events"][i][j].draft==b.arm["events"][i][j].draft
            for f,changed in (("ordered_batch",u["batch"]!=v["batch"]),
                              ("geometry",geometry(u)!=geometry(v)),
                              ("height",u["height"]!=v["height"]),
                              ("width",u["width"]!=v["width"])):
                if changed:
                    first.setdefault(f,pos+1)
        out[k]=dict(position=j+1,first_through_position=first,steps=[u,v],
                    same_draft=same_draft,same_prefix=fields.get("output",513)>j,
                    same_shape=geometry(u)==geometry(v),same_batch=u["batch"]==v["batch"])
    return out


def prefill_scope(a, b, result):
    """Count complete prompts, never pooling requests from different launches."""
    counts = Counter()
    groups = {}
    for key in KEYS[2:]:
        def layout_key(arm):
            return tuple(tuple(c) for c in arm.records[key]["history"])
        x,y = layout_key(a),layout_key(b)
        check(x and y and all(len(c)==6 for c in x+y), "prompt history")
        cuts = tuple(c[:2] for c in x) == tuple(c[:2] for c in y)
        # Compare absolute boundaries and the row's index/total height separately.
        same_rows = cuts and all(u[3:5]==v[3:5] for u,v in zip(x,y))
        group = ("identical_placement" if x==y else "same_rows_different_batch"
                 if same_rows else "same_cuts_different_rows" if cuts else "different_cuts")
        fields = result["per_request"].get(key,{})
        sampled = anchor(a,b,key)
        first = dict(projection_sample=sampled is not None, hidden=fields.get("hidden")==1,
                     logits=fields.get("logits")==1, output=fields.get("output")==1,
                     any_output="output" in fields)
        row = groups.setdefault(group,Counter())
        row["requests"] += 1
        row.update(first)
        counts.update(first)
    check(sum(v["requests"] for v in groups.values())==32 and
          counts["any_output"]+result["measured_exact"]==32, "prompt group coverage")
    return dict(first_difference_counts=dict(counts), groups={k:dict(v) for k,v in groups.items()},
                equal_worker_ranks=sum(k==v for k,v in zip(a.admission,b.admission)),
                equal_submit_ranks=sum(k==v for k,v in zip(a.submits,b.submits)),
                scope="Projection samples anywhere in prompt, first emitted hidden/logits/ID, any ID in 512. Identical placement does not imply identical co-batched requests.")


def report(runs):
    check(tuple(runs) in (("A",),("A","B"),("A","B","R")), "stage prefix")
    arms = {p:index(run) for p,run in runs.items()}
    selected = list(FOCUS)
    pairs = {}
    for left,right in ("AB","RB","AR"):
        if left not in arms or right not in arms:
            pairs[left+right] = None
            continue
        result = differences(arms[left],arms[right])
        pairs[left+right] = result
        for category in ("numeric","measured_numeric","aligned_numeric","output"):
            row = result["first"].get(category)
            if row and row["request"] not in selected:
                selected.append(row["request"])
    for pair,result in pairs.items():
        if result is not None:
            a,b = (arms[k] for k in pair)
            result["first_projection_delta"] = {key:anchor(a,b,key) for key in selected}
            result["prefill"] = prefill_scope(a,b,result)
            result["late_context"] = late_context(a,b,result)
    return dict(diagnostic_only=True, full_model_state=False, causal_attribution=False,
                formal=False, phases={k:dict(owner=v.owner.name,audit_exit=v.rc) for k,v in runs.items()},
                not_evaluated=[p for p in "ABR" if p not in runs],
                scope="AB free, RB B admission replay, AR native under two admission orders",
                indexing="step, output position and order ranks from 1. Slot, offset, prompt and score index from 0. Bonus keyed by target.",
                first_sampling={k:{p:initial(x,k) for p,x in arms.items()} for k in selected},
                comparisons=pairs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("through",choices=("A","B","R"))
    args = cli.parse_args()
    runs = reopen(args.work,args.through)
    print(json.dumps(report(runs),allow_nan=False,separators=(",",":")))
    if any(v.rc for v in runs.values()):
        raise SystemExit(2)

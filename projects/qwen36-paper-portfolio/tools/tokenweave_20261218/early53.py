"""S27 original free Q32 arms versus the earliest *possible* S52 intervention.

Read only. From D/tw19wd, with PYTHONPATH=D/tw52-lse.b6NwYFJg:D/tw19wd:D/tw22paper
and ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 run: python3 -B /path/early53.py --helpers D/pressure02
0 means this historical analysis completed. Neither arm actually ran S52.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

# exp-20261221-tokenweave-free.yaml, operations 052c and 052d.
BINDINGS = {
    "Aobs": ("tw27-na32.twKm5Pps",
             "8c88cf753f43e8d10646ea62fa90498b403ada0bfb06229e3d3b8e3030a8bad0",
             "21da2ebf1f6659002b9687877589a9b83bc94fc53ff5112da591f7d5ba43abf0",
             "b79a5b40a7776bfe848b1187e15862dd53bfbd450c116d24507073e344d016d4"),
    "Bobs": ("tw27-nc32.9PYasCvV",
             "30ecc8da2050c670faa93fcdcda55806f21cba4125ae56f585014ef8830569c5",
             "341396bd6621dd45c9f7a74d5c7b176be9f21506021fc6fd0ed3fec748c67d66",
             "98f610f67d2d301c93b74ea396d929749676a3585b24789c22680174e579ec1d"),
}
READERS = {"q32native27.py":"d057a68b9c16357187b97ca940529c9289d08078e6446f52f122282223d2a482",
           "q32free27.py":"96ae7530729903cf3de0df3ad75788c85f0bf55ffc78e61ba3f9122221e549e7",
           "geometry27.py":"631573df08b537d53b87494426f68ad352d154b4b3319d41ecb8c2fe9d0fd3a1",
           "lse52.py":"8680e4cfb314a2bf76432b4186cf40ed38202484092b4003ea036841793595cf"}
NAMES = ["warmup-%02d"%i for i in range(2)] + ["request-%02d"%i for i in range(32)]
Q = 32768
FOCUS = 22


def need(ok, label):
    if not ok:
        raise ValueError(label)


def pinned(path, pin):
    need(path.is_file() and not path.is_symlink(), "missing or linked receipt")
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == pin, "source or receipt changed " + path.name)
    return raw


def eligible_steps(layout, audit_frame):
    return [step for step,frame in enumerate(layout,1)
            if audit_frame({"rows":frame, "lse52":None})[0]]


def relation(step, possible):
    if not possible:
        return "no_eligible_frame"
    if step < possible[0]:
        return "before"
    if step == possible[0]:
        return "at_first"
    return "later"


def locate(event, position, layout, key):
    need(1 <= event.step <= len(layout), "event clock")
    rows = layout[event.step-1]
    need(0 <= event.slot < len(rows), "event slot")
    prompt,start,width,drafts = rows[event.slot]
    bonus = int(event.role == "bonus")
    prefill = start < Q
    need(prompt == key and (event.start,event.length) == (start,width)
         and event.rows == sum(x[2] for x in rows) and event.width == len(rows)
         and event.offset == sum(x[2] for x in rows[:event.slot])
         and prefill == (event.role == "prefill") and bonus <= drafts
         and (position == 1 and start+width == Q if prefill else
              position > 1 and start == Q+position-2-bonus and width == 1+drafts),
         "event mapping")
    offset = width-1 if prefill else bonus
    return dict(step=event.step, slot=event.slot, query_row=event.offset+offset,
                score_row=event.slot+sum(r[3] for r in rows[:event.slot])+bonus,
                role=event.role, requests=len(rows), rows=event.rows,
                phase="mixed" if event.mixed else "prefill" if prefill else "decode")


def first_hit(changes, events, layouts, key, possible, output_at=None):
    j = next((i for i,changed in enumerate(changes) if changed), None)
    if j is None:
        return None
    u,v = events[0][j],events[1][j]
    left,right = [locate(e,j+1,l,key) for e,l in zip((u,v),layouts)]
    return dict(position=j+1, A=left, B=right, relative_to_first=relation(v.step,possible),
                B_shape_eligible=v.step in possible, same_prior_ids=output_at is None or j+1<=output_at,
                same_draft=u.draft==v.draft, both_have_draft=u.draft is not None and v.draft is not None)


def request(i, arms, key, possible, focus=None):
    ids = [x["rows"][i]["ids"] for x in arms]
    events = [x["events"][i] for x in arms]
    layouts = [x["layout"] for x in arms]
    need(all(len(x)==512 for x in ids+events), "incomplete committed positions")
    args = (events,layouts,key,possible)
    output = first_hit((x!=y for x,y in zip(*ids)), *args)
    pos = output["position"] if output else None

    def event_change(predicate):
        return first_hit((predicate(x,y) for x,y in zip(*events)), *args, output_at=pos)

    # A missing proposal at a bonus/direct position is distinct from two
    # actual proposals with different IDs. Only the latter tests draft values.
    draft = event_change(lambda x,y: x.draft != y.draft)
    proposed = event_change(lambda x,y: x.draft is not None and y.draft is not None
                            and x.draft != y.draft)
    row = dict(request=NAMES[i], output=output, draft=draft, proposed_id=proposed,
               acceptance=event_change(lambda x,y:x.accepted != y.accepted))
    if focus is not None:
        need(i == FOCUS and len(focus)==2 and all(len(x)==512 for x in focus), "focus coverage")
        for trace,ev in zip(focus,events):
            need(all((x["step"],x["slot"],x["position"],x["role"])==(e.step,e.slot,j,e.role)
                     for j,(x,e) in enumerate(zip(trace,ev),1)), "focus event drift")
        for field in ("hidden","logits","top"):
            row[field] = first_hit((x[field]!=y[field] for x,y in zip(*focus)), *args, output_at=pos)
    return row


def totals(rows, field):
    hits = [(r["request"],r[field]) for r in rows if r.get(field) is not None]
    before = [[name,point["position"],point["B"]["step"]] for name,point in hits
              if point["relative_to_first"]=="before"]
    return dict(requests_with_difference=len(hits), before=len(before),
                before_request_position_Bstep=sorted(before,key=lambda z:(z[2],z[0])),
                at_first=sum(p["relative_to_first"]=="at_first" for _,p in hits),
                later=sum(p["relative_to_first"]=="later" for _,p in hits),
                no_eligible_frame=sum(p["relative_to_first"]=="no_eligible_frame" for _,p in hits),
                same_prior_ids=sum(p["same_prior_ids"] for _,p in hits),
                first_output_position=sum(p["position"]==1 for _,p in hits))


def summarize(q, g, hook, arms, focus, keys):
    a,b = arms
    need(len(keys)==len(set(keys))==34 and list(q.OBS.fc.KEYS)==NAMES and q.I==FOCUS,
         "prompt map")
    possible = eligible_steps(b["layout"],hook.audit_frame)
    details = []
    for i,key in enumerate(keys):
        row = request(i,arms,key,possible,focus if i==FOCUS else None)
        if i >= 2:
            # geometry27.blocks has a single global prompt index. Rebind it
            # privately per request, keeping the original sampler checks.
            blocks = q.private(g.blocks,I=i)
            x,y = [blocks(arm,key) for arm in arms]
            cuts = [z["blocks"] for z in (x,y)]
            diff = g.intervals(*cuts)
            row["prefill"] = dict(appearance=[z["first_seen_measured_1based"] for z in (x,y)],
                                  steps=[[r["step"] for r in seq] for seq in cuts],
                                  widths=[[r["q"] for r in seq] for seq in cuts],
                                  first_difference=diff)
        details.append(row)
    scan = q.t.compare(a,b,*focus)
    for k in ("hidden","logits","choice"):
        point=details[FOCUS]["output" if k=="choice" else k]
        need((point["position"] if point else None)==scan["observed_without_context_gate"][k]["first"],
             "trace disagreement")
    measured = details[2:]
    counts = {k:totals(measured,k) for k in ("output","draft","proposed_id","acceptance",
                                            "hidden","logits","top")}
    return dict(owners={role:item[0] for role,item in BINDINGS.items()},
                steps=[len(arm["layout"]) for arm in arms],
                measured_steps=[len(arm["steps"]) for arm in arms],
                possible_B_steps=possible, earliest_B_step=possible[0] if possible else None,
                scope="Global step includes warmup. Steps and committed positions start at 1. "
                      "Slots and rows start at 0. Comparisons use the B clock. Geometry only, "
                      "no proof of graph mode or actual LSE execution. No measured model-layer attribution.",
                nominal_attention_layers=list(hook.LAYERS),
                hidden_logits_scope="request-20, rank 0, committed positions only",
                draft_scope="draft includes absent proposals. proposed_id requires two actual proposals. "
                            "Both are compared at consumption, not their creation step.",
                batch={k:scan[k] for k in ("batch_layout_first","batch_draft_first",
                       "batch_output_or_event_first","matched_through_step","comparable_rows")},
                warmup_exact=sum(x["output"] is None for x in details[:2]),
                measured_exact=sum(x["output"] is None for x in measured),
                prefill_changes={k:sum(r["prefill"]["first_difference"][k] is not None for r in measured)
                                 for k in measured[0]["prefill"]["first_difference"]},
                counts=counts, requests=measured, formal=False, causal_attribution=False,
                numerical_gate_passed=False, performance_credit=False, original_audit_exit=2)


def reopen(helpers):
    d = helpers.parent
    old = d/"tw19wd"
    need(helpers.name=="pressure02" and helpers==helpers.resolve(strict=True), "helper scope")
    paths = {name:(d/"tw52-lse.b6NwYFJg" if name=="lse52.py" else old)/name for name in READERS}
    for name,pin in READERS.items():
        pinned(paths[name],pin)
    import q32native27 as q
    import geometry27 as g
    import lse52 as hook
    for module in (q,q.free,g,hook):
        need(Path(module.__file__).resolve()==paths[module.__name__+".py"], "unexpected reader")
    need(g.free is q.free, "reader conflict")
    contexts,arms,focus = [],[],[]
    for role,(name,manifest,all_files,audit_hash) in BINDINGS.items():
        owner = d.parent/name
        listing = old/(name+".evidence")
        tag = name.split(".")[0]
        need(not owner.is_symlink() and (owner/"exit_code").read_text().strip()=="0"
             and int((old/(tag+"-audit-exit")).read_text())==(0 if role=="Aobs" else 2),
             "incomplete owner")
        pinned(owner/"SHA256SUMS",manifest)
        pinned(listing,all_files)
        q.OBS.svc.check_list(owner,listing,full=True)
        archived = json.loads(pinned(old/(tag+"-audit.json"),audit_hash))
        ctx,(report,arm,rows) = q.reopen(helpers,owner,role)
        need(ctx.length==Q and arm["summary"]["owner"]==name and archived["role"]==role
             and archived["schedule"]=="free" and archived[role]==json.loads(json.dumps(report))
             and arm["summary"]["matched_http_tokens"]==17408, "audit drift")
        if role=="Bobs":
            need(report["coverage"]["prior_complete"] and archived["replay_exact"] is False,
                 "coverage or original verdict")
        contexts.append(ctx)
        arms.append(arm)
        focus.append(rows)
    a,b = contexts
    need(a.prompts==b.prompts and a.env_sha==b.env_sha and a.prompt==b.prompt
         and a.rendered["tw_observe.py"]==b.rendered["tw_observe.py"], "input/environment drift")
    pair = q.OBS.comparison(*arms,True)
    need(json.loads(json.dumps(pair))==archived["pair"], "pair reconstruction")
    result = summarize(q,g,hook,arms,focus,[q.OBS.token_hash(p) for p in b.prompts])
    need(result["measured_exact"]==archived["measured_exact"] and result["batch"]==
         {k:archived["scan"][k] for k in result["batch"]}, "historical alignment")
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--helpers",type=Path,required=True)
    print(json.dumps(reopen(cli.parse_args().helpers.absolute()),sort_keys=True,allow_nan=False))

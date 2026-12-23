"""Read the native R135 and free native A27 traces, never the unobserved B slots."""
import json
from pathlib import Path
import sys
import native135 as r
from native135 import n, w, check


def chunks(arm, key, delta):
    out = []
    end = 16128
    for step, frame in enumerate(arm["layout"],1):
        for slot, (digest, pos, size, draft) in enumerate(frame):
            if key != digest or pos >= 32768:
                continue
            check(pos == end and 0 < size and not draft and step > delta, "prefill coverage")
            end += size
            out.append(dict(step=step-delta, start=pos, rows=size, slot=slot,
                            offset=sum(x[2] for x in frame[:slot]), total=sum(x[2] for x in frame)))
    check(end == 32768, "prompt not filled")
    return out


def location(event, delta):
    return dict(step=event.step-delta, slot=event.slot, offset=event.offset, rows=event.rows,
                requests=event.width, mixed=event.mixed, role=event.role)


def compare(arms, key, index, position, deltas):
    ta,tb = (x["events"][index] for x in arms)
    a,b = (x["rows"][index]["ids"] for x in arms)
    check(len(a) == len(b) == len(ta) == len(tb) == 512, "coverage")
    split = w.first(a,b)
    pieces = [chunks(x,key,z) for x,z in zip(arms,deltas)]
    for p,t,delta in zip(pieces,(ta,tb),deltas):
        check(p[-1]["step"] == t[0].step-delta, "step numbering")
    i = position-1
    return dict(position=position, first_native_output_split=split,
                equal_prefix=a[:i]==b[:i], same_token=a[i]==b[i],
                same_proposal_at_position=ta[i].draft == tb[i].draft if None not in
                    (ta[i].draft,tb[i].draft) else None,
                first_proposal_field_change=next((k for k,(x,y) in enumerate(zip(ta,tb),1)
                                                  if x.draft != y.draft),None),
                packet_roles=[location(t[i],delta) for t,delta in zip((ta,tb),deltas)],
                prefill=pieces)


def run(d, owner):
    ctx=r.prepare(d)
    frozen=r.plan(ctx,d)
    check(frozen==json.loads((r.HOME/"plan.json").read_bytes()),"plan changed")
    x=r.inspect(ctx,owner)
    check(n.s.nat.sequence(x["layout"],ctx.keys)==ctx.keys, "order")
    root=d.parent/"tw27-na32.twKm5Pps"
    check(w.inventory(root)==w.RUNS["A27"][1], "A27 inventory")
    ctrl,(_,a,_)=n.reopen(d/"pressure02",root,"Aobs")
    check(ctx.prompts==ctrl.prompts and ctx.env_sha==ctrl.env_sha, "different inputs")
    arms=(a,x)
    deltas=[len(arm["layout"])-len(w.f.geometry(n.OBS.fc,p/"Aobs"))
            for arm,p in zip(arms,(root,owner))]
    check(all(i>0 for i in deltas), "warmup")
    d0=json.loads(w.pinned(d/"tw130-read.vD96yenF/report.json",
        "eebd03015ee52a5bcef3718386343b6725313bbc74ba3b85e6036dcc14c5e9ae"))
    found={}
    for k,j in d0["vs_B"]["A"]["first_differences"].items():
        i=w.f.KEYS.index(k)
        key=n.s.nat.tw_wave.content(ctx.prompts[i])
        found[k]=compare(arms,key,i,j,deltas)
    return dict(arms=["A27_free_native_observed","R135_ordered_native_observed"], deltas=deltas,
                details=found, candidate_slots_observed=False, causal_attribution=False,
                numerical_gate_passed=False, formal=False, performance_credit=False)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),sort_keys=True))

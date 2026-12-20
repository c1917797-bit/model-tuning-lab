"""Recheck one controlled Q32 candidate against a second native generation.

Run in D/tw19wd: native25.py {plan,run,audit} --helpers D/pressure02.
Only audit takes --owner MAIN_A2_DIR. Only run uses devices, under MAIN.
The new Aobs sees the reference's first-seen prompt order via tw_wave.
No candidate code, sampled values or scheduler decisions enter that service.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import order24 as old
from order24 import s, base, check, sha, digest, blob, private

HERE = Path(__file__).resolve().parent
ORDER = "cdb0f0c981c922e39ed3315e60b38b7233004c7069e8390e6c846378ef5dc66e"
REPORT = "bd60988ed1907278c0f18830ab03f17d7a74616f69435945502ec93c1c6a32e5"
A1, B = "tw19-obs32a.FJ0XuUzu", "tw25-po.xAz1vZwc"
KEY, POSITION, STEP = "request-26", 487, 827
FC = s.free.obs.fc


def original(doc):
    http = doc["alignment"]["http"]
    diff = http["differences"]
    check(doc["length"] == s.Q32 and doc["Aobs"]["owner"] == A1 and
          doc["Bobs"]["owner"] == B and doc["ordered_api_only"] is True and
          http["warm_exact"] == 2 and http["measured_exact"] == 31 and
          set(diff) == {KEY} and diff[KEY]["first_difference"] == POSITION and
          diff[KEY]["roles"] == ["rejected"]*2 and diff[KEY]["steps"] == [STEP]*2 and
          http["first_sampler_layout_difference"] == 831, "original witness")


def reopen(ctx, a, root):
    """Repeat the old observer audit and capture its inspected arm exactly once."""
    raw = blob(HERE/"tw25-po-audit.json")
    check(sha(raw) == REPORT, "original report SHA")
    doc = json.loads(raw)
    original(doc)
    old.bind_prior(ctx, root)
    b = old.inspect(ctx, ctx.scope/B)
    compare = private(old.compare, _compare=private(old._compare, inspect=lambda *_: b))
    fresh = compare(ctx, a, ctx.scope/B)
    check(json.loads(json.dumps(fresh, allow_nan=False)) == doc, "A1/B report drift")
    return b[0]


def configure(ctx, a):
    """Keep A2's site, pins and plugin list independent of the candidate."""
    keys = s.nat.sequence(a["layout"], map(s.nat.tw_wave.content, ctx.prompts))
    window = s.nat.render(keys)
    check(keys == ctx.keys and sha(window) == ctx.binding["window"] and
          ctx.length == s.Q32 and a["summary"]["owner"] == A1, "window binding")
    pins = {"tw_wave.py":sha(window), "tw_observe.py":s.PINS["tw_observe.py"],
            "tw_capture.py":base.SOURCES["tw_capture.py"]}
    check(all(ctx.rendered[name] == value for name,value in pins.items()), "observer drift")

    class Site:
        def __truediv__(self, key):
            check(key in pins, "non-native site")
            if key == "tw_wave.py":
                return NS(read_bytes=lambda:window)
            return HERE/key

    x = NS(**vars(ctx))
    x.mp = NS(stage=private(ctx.mp.stage, HERE=Site()))
    x.rendered = pins
    x.binding = dict(source=A1, source_report=ctx.binding["source_report"],
                     source_plan=a["summary"]["plan_sha256"], layout=a["summary"]["layout_sha256"],
                     replay_role="Aobs", window=sha(window),
                     order_sha256=sha("".join(keys).encode()), prior_order_entry=ORDER,
                     prior_report=REPORT)
    return x


def setup(helpers):
    check(Path(old.__file__).resolve() == HERE/"order24.py" and digest(old.__file__) == ORDER,
          "order24 source")
    ctx, a = old.setup(helpers)
    b = reopen(ctx, a, helpers.parent)
    return configure(ctx, a), a, b


def expected(ctx, root, role, port):
    check(role == "Aobs" and ctx.length == s.Q32, "Q32 Aobs only")
    make = private(base.expected, spec=s.nat.wave_entry.spec, SOURCES=ctx.rendered,
                   __file__=__file__)
    plan, files = make(ctx, root, role, port)
    env = plan["plugin_env"]
    check(env["VLLM_PLUGINS"] == ctx.h.BASE+",q38_observe,q38_wave" and
          env["Q38_OBSERVE_LENGTH"] == str(s.Q32) and env["Q38_WAVE"] == str(root/"q38_wave")
          and not any(k.startswith("Q38_WEAVE") for k in env)
          and plan["plugin_hashes"] == ctx.rendered and plan["simultaneous"] is True,
          "native site or admission drift")
    plan.update(ordered_api_only=True, free_admission=False, natural_replay=ctx.binding)
    return plan, files


_run = private(base.run, expected=expected)


def inspect(ctx, owner):
    check(owner.name not in (A1,B) and owner.parent == ctx.scope, "independent MAIN owner")
    entry = NS(q64=base.q64, expected=expected)
    raw = private(s.free.obs.arm, entry=entry)
    ordered = private(s.ordered.audit, read_arm=raw, validate=s.nat.validation(ctx.keys))
    a2 = ordered(ctx, owner, "Aobs")
    root = owner/"Aobs"
    check(not (root/"q38_first22").exists() and not (owner/"Bobs").exists(),
          "non-native evidence")
    log = "\n".join((root/f"server.{k}").read_text(errors="replace") for k in ("stdout","stderr"))
    a2["summary"]["workspace"] = s.depth.reserve(log, "Aobs")
    return a2


def prefix(x, y):
    """Check all emitted tokens before step 827, plus this step's input drafts."""
    first = FC.first_diff(x["layout"], y["layout"])
    layout = min(len(x["layout"]), len(y["layout"])) >= STEP and (first is None or first > STEP)
    def before(arm):
        past, proposals = [], []
        for row,events in zip(arm["rows"],arm["events"]):
            n = sum(e.step < STEP for e in events)
            past.append((row["ids"][:n], events[:n]))
            proposals.append([e.draft for e in events if e.step == STEP and e.role != "bonus"])
        return past, proposals
    left, dl = before(x)
    right, dr = before(y)
    return dict(layout_through_step=layout, prior_ids=all(l[0]==r[0] for l,r in zip(left,right)),
                prior_events=all(l[1]==r[1] for l,r in zip(left,right)), step_drafts=dl==dr)


def pair(x, y):
    out = s.nat.align(x, y)
    http = out["http"]
    out["exact"] = (out["same_layout"] and http["warm_exact"] == 2 and
                    http["measured_exact"] == 32 and
                    all(v == n for k,n in (("warm_matches",1024),("measured_matches",16384))
                        for v in out[k].values()))
    out["at_827"] = prefix(x,y)
    return out


def diagnosis(a, a2, b):
    arms = (a, a2, b)
    for k in ("owner","plan_sha256","sse_set_sha256"):
        check(len({x["summary"][k] for x in arms}) == 3, "repeated "+k)
    i = FC.KEYS.index(KEY)
    tokens = [x["rows"][i]["ids"] for x in arms]
    events = [x["events"][i][POSITION-1] for x in arms]
    check(FC.first_diff(tokens[0],tokens[2]) == POSITION and
          all(e.step == STEP and e.role == "rejected" for e in events[::2]), "old conflict drift")
    aa, ab = pair(a,a2), pair(a2,b)
    witness = dict(key=KEY, position=POSITION, steps=[e.step for e in events],
                   roles=[e.role for e in events], same_draft=len({e.draft for e in events}) == 1,
                   same_prefix=tokens[0][:POSITION-1] == tokens[1][:POSITION-1] == tokens[2][:POSITION-1],
                   id_relation=FC.category(*(row[POSITION-1] for row in tokens)),
                   full_response_relation=FC.category(*tokens),
                   matched_context=all(e.step == STEP for e in events) and
                   all(all(z["at_827"].values()) for z in (aa,ab)))
    if not witness["matched_context"] or not witness["same_prefix"]:
        finding = "changed_context_or_earlier_outputs"
    elif witness["id_relation"] == "B_differs":
        finding = "native_repeat_agrees_with_A1_at_487"
    elif witness["id_relation"] == "A1_differs":
        finding = "native_repeat_agrees_with_B_at_487"
    else:
        finding = "third_value_at_487"
    return dict(A1_A2=aa,A2_B=ab,witness=witness,finding=finding)


def audit(ctx, a, b, owner):
    a2 = inspect(ctx, owner)
    results = diagnosis(a,a2,b)
    return dict(length=s.Q32, role_order=["A1","A2","B"], binding=ctx.binding,
                A1=a["summary"], A2=a2["summary"], B=b["summary"], **results,
                first_appearance=a2["first"] == a2["dispatched"] == ctx.keys[2:],
                original_conflict_preserved=True, formal=False, formal_performance=False,
                causal_attribution=False, numerical_gate_passed=False, free_admission=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("plan","run","audit"))
    cli.add_argument("--helpers", type=Path, required=True)
    cli.add_argument("--owner", type=Path)
    opt = cli.parse_args()
    check(bool(opt.owner) == (opt.action == "audit"), "audit requires --owner")
    ctx,a,b = setup(opt.helpers.resolve(strict=True))
    if opt.action == "run":
        _run(ctx,"Aobs")
        return
    if opt.action == "plan":
        plan,_ = expected(ctx,Path("/plan/Aobs"),"Aobs",1)
        out = dict(plan_only=True, length=s.Q32, role="Aobs", binding=ctx.binding,
                   plugins=plan["plugin_hashes"], env=plan["plugin_env"],
                   launcher=plan["launcher_sha"], formal=False)
    else:
        out = audit(ctx,a,b,opt.owner.resolve(strict=True))
    print(json.dumps(out,sort_keys=True,allow_nan=False))
    if opt.action == "audit" and not (out["A1_A2"]["exact"] and out["A2_B"]["exact"]
                                     and out["first_appearance"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

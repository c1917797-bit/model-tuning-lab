"""Compare live S206 B layouts to the single same-wheel S350 observer per profile.

The observer anchors sampler/cache behavior on its own inputs and order.
No measured merge value or projection not logged is inferred as verified.
"""
import ast
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
import zipfile

from audit285 import align
import equivalence178 as eq
import order174
import positions176
import vtc22_guard as guard
from pair186 import WHEEL
from ranks173 import workers
from shape299 import analyze, bound, digest, need, read, tag, tree

FORMAL = {32: "fe15c4735955e292d0f95063eb22697c121ae466440c30e47d62ca04224bf0e8",
          64: "6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c"}
TERMINAL = "49b2fd848c5b2d049696305bee9e0697f09a5dabba853ff6cdcf10abc5e67eab"
VERIFY = {
    32: ("tw174-check.Ozx7gRpJ","8c5e77542fceabeafe492d255426b2b2bdf653941109fbf94c7465513221eb81"),
    64: ("tw174-check.GVFrpp0E","c73e5bd1102e357e2c4312631475ae5d0e458aaeac785f83674aaf94e3edc5c2"),
}


def minimum_cover(cases):
    """Report all minimum covers. Never choose by answer, speed or score."""
    total = set().union(*cases.values())
    for n in range(len(cases)+1):
        choices = [list(c) for c in combinations(sorted(cases), n)
                   if set().union(*(cases[i] for i in c)) == total]
        if choices:
            return dict(missing=len(total), rounds=n, choices=choices)


def relative(steps, changes):
    """Keep earlier and current-step exposure separate, even at the boundary."""
    need(steps == sorted(set(steps)) and all(x > 0 for x in steps+changes), "steps")
    def label(t):
        if not steps:
            return "absent"
        if t < steps[0]:
            return "earlier"
        return "at" if t in steps else "later"
    return dict(Counter(map(label, changes)))


def reopen(e, k, row, role, rnd):
    owner = e/row["owner"]
    root = owner/role
    need(owner.parent == e and root.resolve(strict=True) == root and
         read(owner/"exit_code") == 0 and tree(root) == row["tree"], "service seal")
    entry = read(root/"ENTRY_PLAN.json")
    need(entry["owner"] == owner.name, "owner")
    if rnd:
        slot = entry["slot"]
        need(row["profile"] == k and slot["round"] == row["round"] == rnd
             and row["arm"] == slot["arm"] == ("A" if role == "native" else "B")
             and not row["diagnostic"] and row["eligible"] and not entry["profiling"],
             "formal binding")
        client = row["receipt"]
    else:
        slot = entry
        need(role == "Bobs" and digest(owner/"SHA256SUMS") == row["manifest"]
             and not row["formal"], "observer")
        client = row["client"]
    stream = order174.packets(root, k, client)
    if role == "native":
        need(not slot["plugin_env"] and not (root/"q38_weave").exists(), "baseline")
        return stream
    need(slot["wheel"]["sha256"] == WHEEL and slot["plugin_env"]["Q38_WEAVE_MODE"] == "measure"
         and (not rnd or row["wheel"] == WHEEL), "wheel or mode")
    return root, stream, slot["plugins"] if rnd else slot["wheel"]["files"]


def inspect(root, k, stream, plugins, sources, verify):
    need(all(plugins.get(n) == h for n,h in sources.items()), "wheel source")
    proof = workers(root, k, plugins, mode="verify" if verify else "measure")
    path = root/"q38_weave"
    events = list(map(json.loads, (path/"vtc22/vtc22-0.jsonl").read_bytes().splitlines()))[2:]
    proj = list(map(json.loads, (path/"rank-0.jsonl").read_bytes().splitlines()))[1:]
    frames = stream["frames"]
    data, summary = analyze(frames, events, proj, verify)
    return data, summary, align(frames,events), proof


def numerical(e,k,sources):
    base = e.parent/"continuation-48h-20261224T090302Z.xcQBvQAK"
    name, pin = VERIFY[k]
    row = bound(base/name/f"result-{k}.json",pin)
    owner = base/row["owner"]
    root = owner/"candidate"
    log = owner/"stdout.log"
    need(owner.parent==base and root.resolve(strict=True)==root and read(owner/"exit_code")==0
         and row["wheel"]==WHEEL and row["profile"]==k and row["diagnostic_only"]
         and digest(owner/"SHA256SUMS")==row["manifest"]
         and (owner/"SHA256SUMS").read_text().splitlines().count(digest(log)+"  stdout.log")==1
         and log.read_text().splitlines().count("DIAGNOSTIC_TREE "+tree(root))==1, "numerical seal")
    entry = read(root/"ENTRY_PLAN.json")
    need(tag(entry)==row["entry"] and entry["release"]==WHEEL and
         entry["plugin_env"]["Q38_WEAVE_MODE"]=="verify", "numerical entry")
    stream = order174.packets(root,k,row["client"])
    data, summary, _, proof = inspect(root,k,stream,entry["plugins"],sources,True)
    need(proof==row["proof"] and summary["vtc_hits_tp4"]==proof["direct_calls"] and
         summary["projection_checks_each_side_tp4"]==proof["input_checks"]==proof["output_checks"],
         "numerical recalculation")
    return data, summary


def active(e, k, row, rnd, sources):
    root, stream, plugins = reopen(e, k, row, "candidate" if rnd else "Bobs", rnd)
    data, summary, aligned, proof = inspect(root,k,stream,plugins,sources,False)
    need(summary["vtc_hits_tp4"] == proof["direct_calls"] and
         (not rnd or (row["direct_calls"] == proof["direct_calls"] and
                      len(stream["frames"]) == row["steps"] and len(aligned) == row["mixed_steps"])), "coverage")
    return stream, data, summary, aligned


def delta(reference, steps, frames):
    # A match means that this four-element layout and layer occurred in
    # the observed run, not that the data, branch results or timings match.
    missing = Counter()
    unseen = []
    geometry = []
    for step, event in steps.items():
        p,c,d,g = frames[step-1]
        if (p,c,d,g,g-d) not in reference["mixed"]:
            geometry.append(step)
        if event["hits"]:
            shape = tuple(event["shape"])
            gap = [i for i in event["hits"] if shape+(i,) not in reference["vtc_shape"]]
            if gap:
                unseen.append(step)
                missing.update(shape+(i,) for i in gap)
    return missing, unseen, geometry


def specialize(source, proven):
    """Compare the guarded definitions with a build from historical receipts."""
    expected = guard.render(proven).decode()
    actual = eq.vtc(source, True)
    left, right = eq.definitions(actual), eq.definitions(expected)
    need(len(left) == 14 and left == right, "merge definitions")
    for symbol in ("PINS", "LAYERS", "SITE", "MERGE", "CONDITION", "_VTC22_FULL48"):
        need(ast.dump(eq.assignment(actual,symbol)) == ast.dump(eq.assignment(expected,symbol)),
             "merge constant " + symbol)


def historical(e, wheel):
    base = e.parent/"continuation-7d-20261217T090302Z"
    layout = base/"hypic-c16-v030.ij5eJbRr/tw22stack64/tw22-sv64-layout.json"
    events = guard.records(base/guard.OWNERS["verify"][0],layout,"verify")
    proven = Counter(tuple(r["shape"]) for r in events if r["hits"] == guard.LAYERS
                     and r["checked"] == 48 and not r["fallback"] and not r["failed"])
    need(len(proven)==25, "historical groups")
    with zipfile.ZipFile(wheel) as f:
        specialize(f.read("q38_weave/vtc22.py").decode(), set(proven))
    return proven


def profile(e, x, y, k, sources, proven):
    trials = bound(x/f"report{k}.json", FORMAL[k])
    key = f"state350-q{k}"
    obs = bound(y/(key+".json"), bound(y/"terminal.json", TERMINAL)["arms"][key])
    anchor, reference, summary, _ = active(e, k, obs, 0, sources)
    verify, verified = numerical(e,k,sources)
    rounds, cases, shape_sets, checks = [], {}, {}, {}
    for rnd, (a,b) in enumerate(trials["pairs"], 1):
        native = reopen(e,k,a,"native",rnd)
        stream, data, counts, steps = active(e,k,b,rnd,sources)
        compared = positions176.changes(native,stream)
        need(compared["matched"] == trials["free_schedule"][rnd-1]["measured_exact"], "first changes")
        replay = order174.compare(anchor, stream)
        times = [r["candidate"]["step"] for r in compared["changes"]]
        missing, unseen, geometry = delta(reference, steps, stream["frames"])
        need(set(missing) == set(data["vtc_shape"])-set(reference["vtc_shape"]), "layout coverage")
        possible = set(data["projection_eligible_n"])-set(reference["projection_eligible_n"])
        untested, gaps, _ = delta(verify, steps, stream["frames"])
        historical_steps = []
        if k == 64:
            need(all(r[:4] in proven for r in data["vtc_shape"]), "outside guarded layout")
            for layout in sorted({r[:4] for r in untested}):
                historical_steps.append(dict(layout=layout, complete_steps=proven[layout],
                                             checked_calls_tp4=proven[layout]*48*4))
        proj_gap = set(data["projection_eligible_n"])-set(verify["projection_logged_n"])
        checks[rnd] = set(untested)
        cases[rnd] = set(missing)
        shape_sets[rnd] = set(data["mixed"])-set(reference["mixed"])
        rounds.append(dict(round=rnd, matched=compared["matched"], mixed=len(steps),
                           identical_visible_steps=anchor["frames"]==stream["frames"],
                           same_id_sequences_vs_observer=replay["matched"],
                           same_http_rank_vs_observer=replay["same_http_rank"],
                           actual_direct_tp4=counts["vtc_hits_tp4"], unseen_direct_tp4=4*sum(missing.values()),
                           outside_observer_layouts=sorted({r[:4] for r in missing}),
                           outside_verify_layouts=sorted({r[:4] for r in untested}),
                           separate_historical_evidence=historical_steps,
                           outside_verify_direct_tp4=4*sum(untested.values()),
                           outside_verify_steps=gaps, first_change_vs_verify_gap=relative(gaps,times),
                           outside_both_layers=len(set(missing) & set(untested)),
                           outside_verify_projection_rows=sorted(n for n, in proj_gap),
                           unseen_layouts=len({r[:4] for r in missing}),
                           unseen_layout_steps=unseen, first_change_vs_missing_layout=relative(unseen,times),
                           unseen_mixed_step_count=len(geometry), first_unseen_mixed_step=geometry[0] if geometry else None,
                           first_change_vs_missing_geometry=relative(geometry,times),
                           additional_eligible_rows=sorted(n for n, in possible)))
    need(len(rounds)==3 and sum(r["matched"] for r in rounds)=={32:71,64:14}[k], "complete protocol")
    return dict(observer=summary, verify=verified, rounds=rounds,
                verify_layout_layer_cover=minimum_cover(checks), layout_layer_cover=minimum_cover(cases),
                mixed_geometry_cover=minimum_cover(shape_sets))


def audit(e, wheel):
    need(digest(wheel)==WHEEL, "wheel")
    with zipfile.ZipFile(wheel) as f:
        sources={s:sha256(f.read(s)).hexdigest() for s in f.namelist() if s.endswith(".py")}
    need(len(sources)==7, "package")
    x, y = e/"tw202-pairs.byqoKWRE", e/"tw202-pairs.state350.mPFQwM6Z"
    proven = historical(e,wheel)
    return dict(profiles={str(k):profile(e,x,y,k,sources,proven) for k in (32,64)}, wheel=WHEEL,
                historical_layouts=len(proven), same_wheel_credit_from_history=False,
                diagnostic_only=True, worker_order_proven=False, activation_is_not_numerical_proof=True)


if __name__=="__main__":
    print(json.dumps(audit(*map(Path,sys.argv[1:])), sort_keys=True, allow_nan=False))

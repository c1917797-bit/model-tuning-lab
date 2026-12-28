"""Relate S299 coverage gaps to observed first differences, no live engine."""
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile

from audit285 import align, totals, mixed, require
import shape299


PAIR = "317f32d7915d0795573bd62e97ff268285752e3b83e0707cf9dac2ddbaca8c9f"
B = "824ed58202ac71a3ef6280aed1b7782eb07748289394b323b3ef5fb9fb460baf"
GAP = (20, 2688, 0, 20)


def classify(steps, changes):
    require(steps == sorted(set(steps)) and all(x > 0 for x in steps+changes), "order")
    def position(x):
        if not steps:
            return "no_gap_in_round"
        if x in steps:
            return "at_gap"
        return "before" if x < steps[0] else "later"
    return dict(Counter(position(x) for x in changes))


def locate(frames, events):
    result = []
    for i, ev in align(frames, events).items():
        if ev["hits"] and tuple(ev["shape"]) == GAP:
            require(len(ev["hits"]) == 48 and tuple(frames[i-1]) == (1,2688,10,20), "guard")
            result.append(i)
    return result


def run(wheel):
    import state291 as driver
    c, q = driver.c, driver.q
    directory = Path.cwd()
    require(directory == driver.HERE and c.digest(wheel) == c.WHEEL, "observer and release")
    state = shape299.bound(directory/"result.json", PAIR)
    observer = shape299.bound(directory/"state291-b.json", B)
    require(state["observed_exact"] and state["bound_response"] and observer["geometry"] and
            observer["matches_s252"] and observer["pool"] == 924, "observer result")
    root = q.E/observer["owner"]/"Bobs"
    require(c.n.runner.tree(root) == observer["tree"], "Bobs tree")
    with zipfile.ZipFile(wheel) as z:
        valid = totals(z.read("q38_weave/vtc22.py"))
    report = shape299.bound(q.E/shape299.MEASURE/"report64.json",shape299.REPORT)
    scope = shape299.audit(q.E)
    gaps = scope["union_against_s245"]["vtc_shape"]["gaps"]
    require(gaps == [dict(key=list(GAP),layers="all48",times_per_layer=4)],"only gap")
    rows = []
    for i, (a,b) in enumerate(report["pairs"],1):
        receivers = []
        for arm, rec in [("native",a),("candidate",b)]:
            p = q.E/rec["owner"]/arm
            require(rec["round"] == i and q.runner.tree(p) == rec["tree"], "service")
            receivers.append(c.n.order174.packets(p,64,rec["receipt"]))
        native, free = receivers
        events, _ = mixed(q.E/b["owner"],valid)
        steps = locate(free["frames"],events)
        changes = c.changes(native, free)["changes"]
        observed = False
        if i == 2:
            shadow = c.n.order174.packets(root,64,observer["client"])
            require(free["frames"] == shadow["frames"],"observed frame order")
            check = shape299.workers(root,observer_plugins(root),False)[0]
            require(locate(shadow["frames"],check) == steps,"observed hits")
            observed = True
        rows.append(dict(round=i, steps=steps, observer_pair=observed, differences=len(changes),
                         first_steps=classify(steps,[x["candidate"]["step"] for x in changes])))
    require([len(r["steps"]) for r in rows] == [0,2,2] and
            [r["differences"] for r in rows] == [26,29,27], "complete")
    return dict(rounds=rows, shape=GAP, formal=False, lossless=False, arithmetic_shadow=False,
                scope="Measured step numbers are one-based. A first difference is the emitting step. "
                      "An earlier step may still contribute. S291 compared active state, not the merge values.")


def observer_plugins(root):
    return shape299.read(root/"ENTRY_PLAN.json")["wheel"]["files"]


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False))

"""S130. Bound whether the first recorded decode substitution can fix earlier splits.

Use engine step counts, never timestamps from a buffered client. At MTP1 at
most two output tokens per request originate in one target step. This is a
necessary-condition check, not an attribution of a token to a worker row.
"""
from pathlib import Path
import json
import sys
from types import ModuleType

import read130 as f
from anchor59 import check, pinned, READER


def budget(steps, pairs, first, differences):
    n, m, calls = first
    check(n >= 2 and m == n*2-1 and calls == 16 and len(steps) >= 256, "geometry")
    matches = [i+1 for i, t in enumerate(steps) if tuple(t) == (0, 0, n, m)]
    possible = [i+1 for i, (p, c, k, v) in enumerate(steps)
                if p == c == 0 and k >= 2 and v == k*2-1]
    check(matches and possible and pairs == 1, "MTP1 only")
    def bound(i):
        remaining = len(steps)-i+1
        floor = max(1, 513-2*remaining)
        return dict(first_step=i, remaining_inclusive=remaining, earliest_token=floor,
                    before_bound=sorted(k for k, pos in differences.items() if pos < floor))
    return dict(measured_steps=len(steps), possible_steps=len(possible),
                first_possible=bound(possible[0]), first_receipt_shape=bound(matches[0]),
                receipt_shape_occurrences=len(matches))


def run(d):
    r = d.parent
    b = r/"tw130-v1.RHHweQw0"/"candidate"
    a = r/f.HISTORY["A"][0]
    doc = json.loads(pinned(d/"tw130-read.vD96yenF"/"report.json",
                     "eebd03015ee52a5bcef3718386343b6725313bbc74ba3b85e6036dcc14c5e9ae"))
    cov = json.loads(pinned(d/"tw130c32.YAUDl1pO"/"tw130-v1-coverage.json",
                     "ec6580c2dc97b61ecd22a69241a84516e79ff6714b185b40db98e6163ad28472"))
    first = cov["route130"]["first"]
    check(first["ranks"] == [0,1,2,3] and len(first["batches"]) == 1 and
          first["calls"] == 64, "partial prefix")
    fc = ModuleType("free_compare")
    exec(compile(pinned(d/"tw19wd/free_compare.py", READER), "<free_compare>", "exec"), vars(fc))
    argv = fc.read(b/"ENTRY_PLAN.json")["argv"]
    spec = json.loads(argv[argv.index("--speculative-config")+1])
    check(spec["method"] == "qwen3_5_mtp", "method")
    diffs = doc["vs_B"]["A"]["first_differences"]
    out = budget(f.geometry(fc, b), spec["num_speculative_tokens"], first["batches"][0], diffs)
    # Control runs are observed, not interchangeable with native unobserved timing.
    names = ["tw19-obs32a.FJ0XuUzu","tw27-na32.twKm5Pps","tw42-f1a.y6P5RMYn",
             "tw60-c1a.XBCWi3SF","tw64-r1a.2fDZ5e7U","tw69-f1a.DwFzXn27","tw72-p32.IxvGtXJx"]
    def read(root, key):
        p = root/"client"/key
        check((p/"request.json").read_bytes() == (a/"client"/key/"request.json").read_bytes(),
              "request bytes")
        return fc.case(p, fc.read(root/"client/CLIENT_RESULT.json")["measured"][int(key[-2:])],
                       32768, True)["ids"]
    target = {k: read(b,k) for k in diffs}
    saved = {}
    for name in names:
        root = r/name/"Aobs"
        plan = fc.read(root/"ENTRY_PLAN.json")
        check(plan["arm"] == "Aobs" and plan["simultaneous"] and not plan.get("ordered_sha")
              and [x["key"] for x in plan["spec"]["plugins"]] == ["q38_observe"]
              and fc.read(root.parent/"exit_code") == 0, "observer control")
        seq = {k: read(root,k) for k in diffs}
        saved[name] = [k for k,j in diffs.items() if seq[k][:j] == target[k][:j]]
    out.update(observed_controls=saved, missing_from_observed=sorted(set(diffs).difference(*saved.values())),
               assumptions="Logged complete target steps, one target and at most one draft per request per step. First receipt is a shape, not a row trace.",
               causal_attribution=False, numerical_gate_passed=False, performance_credit=False)
    return out


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), sort_keys=True))

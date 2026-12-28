"""S338 held out against whole, pinned S206 services and S205/207 controls.

No request is replayed. A matching request in a different service is a witness
only. Never substitute a union of per-prompt matches for one complete service.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import order174 as o
import positions176
import response179
import run162
from bound227 import CONTROLS
from q64_audit import closed
from recipe222 import PINS, WHEEL, check, digest, read

S342 = "760ab6d2c6c05f808c7727e4d04c8e0459516cdc345c49514359f0b56c2132bc"
INSTALL = "b883fd14de6934a870cfa413d6519cfaf20c7e5024b1cebdcce6fe313da5353e"
GROUPS = ("A1", "other_free_A", "controlled_C_only", "unseen")
KEYS = o.fc.KEYS[2:]


def all_streams(e, k):
    """Return three free A, three free B, three ordered native C and one S338."""
    e = Path(e).resolve(strict=True)
    check(k in (32, 64), "profile")
    seen = set()

    def arm(name, role):
        home = e/name
        check(home.parent == e and home.resolve(strict=True) == home and
              name not in seen and (home/role).resolve(strict=True) == home/role, "owner")
        seen.add(name)
        closed(home)
        return home/role

    src = e/"tw202-pairs.byqoKWRE"/f"report{k}.json"
    check(digest(src) == PINS[k], "S206 pin")
    z = read(src)
    a, b, c = [], [], []
    folder, refs = CONTROLS[k]
    pool = None if k == 32 else 892
    for i, (pair, free, ref) in enumerate(zip(z["pairs"], z["free_schedule"], refs, strict=True), 1):
        for rec, role, group, wheel in zip(pair, ("native", "candidate"), (a, b), (None, WHEEL), strict=True):
            path = arm(rec["owner"], role)
            check(rec["round"] == i and rec["profile"] == k and rec["wheel"] == wheel and
                  rec["tree"] == run162.tree(path) and rec["receipt"] == rec["client_sha256"], "S206 run")
            group.append(o.packets(path, k, rec["client_sha256"]))
        key, pin = ref
        audit = e/folder/(key+".audit.json")
        check(digest(audit) == pin, "control pin")
        r = read(audit)
        check(r["formal_report"] == PINS[k] and not r["formal"] and r["profile"] == k and
              r["key"] == key and r["blocks"] == pool and r["three"]["response_control_exact"], "control link")
        path = arm(r["owner"], "native")
        check(digest(path.parent/"SHA256SUMS") == r["manifest"], "control manifest")
        c.append(o.packets(path, k, r["client"]))
        check(response179.compare(a[-1], b[-1], c[-1]) == r["three"] and
              free["measured_exact"] == r["three"]["native_vs_release"], "control replay")
    src = e/"tw342-read.xfoqjiZV"/"receipt.json"
    check(digest(src) == S342, "S342 pin")
    z = read(src)
    check(z["job"] == "tw202-pairs.install338.XlYZfIMk" and z["pin"] == INSTALL and z["wheel"] == WHEEL
          and z["buffers"] == 6 and z["install_check"] and not z["formal"], "S338 binding")
    r = z["profiles"][str(k)]
    path = arm(r["owner"], "candidate")
    check(r["profile"] == k and r["tree"] == run162.tree(path) and r["pool"] == pool, "S338 run")
    h = o.packets(path, k, r["client"])
    check(len(seen) == 10 and o.compare(a[0], h)["matched"] == r["match"], "S338 matched")
    return a, b, c, h


def streams(e, k):
    """Return (A rounds, B rounds, S338), each stream in order174.packets format."""
    a, b, _, h = all_streams(e, k)
    return a, b, h


def inspect(a, b, c, h):
    check(len(a) == len(b) == len(c) == 3, "three rounds")
    services = {}
    for i, (x, y, z) in enumerate(zip(a, b, c, strict=True), 1):
        check(response179.compare(x, y, z)["response_control_exact"], "native C vs B")
        services[f"A{i}"] = x
        services[f"C{i}"] = z

    summaries, firsts = {}, {}
    for name, stream in services.items():
        check(set(h["rows"]) == set(o.fc.KEYS) and all(
            h["rows"][key]["cached"] == stream["rows"][key]["cached"] and
            len(h["rows"][key]["ids"]) == sum(h["rows"][key]["widths"]) == 512
            for key in o.fc.KEYS), "holdout protocol")
        cmp = o.compare(stream, h)
        same_widths = sum(h["rows"][key]["widths"] == stream["rows"][key]["widths"] for key in KEYS)
        firsts[name] = {r["key"]: r["position"] for r in cmp["different"]}
        same_order = stream["order"] == h["order"]
        same_starts = stream["start"] == h["start"]
        same_frames = stream["frames"] == h["frames"]
        summaries[name] = dict(matched=cmp["matched"], same_http_ranks=cmp["same_http_rank"],
                               same_http_order=same_order, same_prefill_ends=same_starts,
                               first_geometry_change=cmp["first_geometry_delta"], same_frames=same_frames,
                               same_packet_widths=same_widths, first_differences=firsts[name],
                               complete_observed_schedule=same_order and same_starts and same_frames
                               and same_widths == len(KEYS))

    source = Counter()
    stable = {"free_A": [], "all_native": []}
    by_key = {}
    for key in KEYS:
        witnesses = [n for n in services if key not in firsts[n]]
        kind = ("A1" if "A1" in witnesses else "other_free_A" if any(n.startswith("A") for n in witnesses)
                else "controlled_C_only" if witnesses else "unseen")
        source[kind] += 1
        for group, samples in (("free_A", a), ("all_native", a+c)):
            if all(t["rows"][key]["ids"] == a[0]["rows"][key]["ids"] for t in samples):
                stable[group].append(key)
        by_key[key] = dict(source=kind, witnesses=witnesses, stable_A=key in stable["free_A"],
                           stable_six=key in stable["all_native"])

    delta = positions176.changes(a[0], h)
    for row in delta["changes"]:
        row.update(by_key[row["key"]])
    stability = {}
    for group, keys in stable.items():
        misses = [key for key in keys if key in firsts["A1"]]
        stability[group] = dict(total=len(keys), matched=len(keys)-len(misses), keys=keys, mismatches=misses)
    return dict(native_services=summaries, source_counts={n: source[n] for n in GROUPS}, stability=stability,
                vs_A1=delta, same_http_order_services=[n for n, s in summaries.items() if s["same_http_order"]],
                complete_schedule_services=[n for n, s in summaries.items() if s["complete_observed_schedule"]],
                exact_schedule_and_output_services=[n for n, s in summaries.items()
                                                    if s["complete_observed_schedule"] and s["matched"] == 32],
                free_all_equal=all(summaries[f"A{i}"]["matched"] == 32 for i in range(1, 4)),
                order_hypothesis_only=True, worker_state_proven=False, formal=False)


if __name__ == "__main__":
    root, = sys.argv[1:]
    print(json.dumps(dict(S342=S342, S206=PINS, wheel=WHEEL, formal=False,
                          profiles={k: inspect(*all_streams(root, k)) for k in (32, 64)}),
                     sort_keys=True, allow_nan=False))

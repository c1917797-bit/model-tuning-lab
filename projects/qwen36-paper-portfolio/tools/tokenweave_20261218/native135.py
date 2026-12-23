"""One controlled Q32 native generation for the S130 HTTP order hypothesis.

Only order the inputs. No historical generation results or state enter the
native service. An observed native reconstruction is not an original free run.
Use from a fresh sibling of tw19wd. MAIN exclusively launches the run mode.
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import q32native27 as n
import slot133 as w
from q32native27 import check, digest, private, sha

HOME = Path(__file__).resolve().parent
S133 = ("tw133-slots.tU8cpSlA/report.json",
        "bde962fb550d9387f2bf78795914099830e1aaef4307b9a52cf744c66e0bbe07")
PARENT = "tw130-v1.RHHweQw0"


def order(rows):
    names = list(w.f.MEASURED)
    check(set(rows) == set(names) and len({r["first"] for r in rows.values()}) == 32, "first times")
    return list(w.f.KEYS[:2]) + sorted(names, key=lambda k: rows[k]["first"])


def prepare(d):
    check(d.is_absolute() and d.resolve(strict=True) == d and HOME.parent == d, "scope")
    doc = json.loads(w.pinned(d/S133[0], S133[1]))
    check(doc["arms"]["B"]["http_order_fits"] and
          all(doc["arms"][k]["actual_starts_matching_http_order"] == 32 for k in ("A27", "C27")),
          "HTTP ordering hypothesis not supported")
    for p, h in n.PINS.items():
        check(digest(d/"tw19wd"/p) == h, "unexpected S27 source")
    ctx = n.free.setup(d/"pressure02", "Aobs")
    src = d.parent/w.B[0]
    check(w.inventory(src.parent) == w.B[1] and ctx.scope == d.parent, "S130 inventory")
    fc = n.OBS.fc
    result = fc.read(src/"client/CLIENT_RESULT.json")
    rows = {k:fc.case(src/"client"/k, result["measured"][i], 32768, True)
            for i,k in enumerate(w.f.MEASURED)}
    seq = order(rows)
    names = {k:n.s.nat.tw_wave.content(v) for k,v in zip(w.f.KEYS, ctx.prompts)}
    for k in seq:
        req = fc.read(src/"client"/k/"request.json")
        check(n.s.nat.tw_wave.content(req["prompt"]) == names[k], "prompt changed")
    keys = [names[k] for k in seq]
    check(len(set(keys)) == len(keys) == 34 and ctx.arm == "A", "membership")
    window = n.s.nat.render(keys)
    original = ctx.mp.stage.__globals__["HERE"]

    class Site:
        def __truediv__(self,key):
            if key == "tw_wave.py":
                return NS(read_bytes=lambda:window)
            check(key in ("tw_capture.py", "tw_observe.py"), "native observer only")
            return original/key

    ctx.mp = NS(stage=private(ctx.mp.stage, HERE=Site()))
    ctx.rendered = dict(ctx.rendered, **{"tw_wave.py":sha(window)})
    ctx.keys = keys
    ctx.binding = dict(source=PARENT, source_inventory=w.B[1], report=S133[1],
                       replay_role="Aobs", window=sha(window), order_sha256=sha("".join(keys).encode()),
                       order_origin="hypothesis from first SSE arrivals, not observed worker order",
                       diagnostic_only=True, formal=False)
    return ctx


expected = private(n.NATIVE.expected, __file__=__file__)
inspect = private(n.NATIVE.inspect, expected=expected)


def plan(ctx, d):
    check(n.base.q64.sha_env(ctx.env) == ctx.env_sha, "actual base environment differs from A")
    p, _ = expected(ctx, Path("/plan/Aobs"), "Aobs", 1)
    b = n.OBS.fc.read(d.parent/w.B[0]/"ENTRY_PLAN.json")
    def args(x):
        argv = list(x["argv"])
        argv[argv.index("--port")+1] = "PORT"
        return argv
    check(args(p) == args(b) and p["pins"] == b["pins"] and p["base_env_sha"] == b["base_env_sha"]
          and p["simultaneous"] and b["simultaneous"], "runtime or launch parameters")
    return dict(binding=ctx.binding, launcher=p["launcher_sha"], plugins=p["plugin_hashes"],
                original_B_unchanged=True, timing_credit=False)


def audit(ctx, d, owner):
    check(owner.parent == d.parent and owner.name.startswith("tw135-r2."), "new native owner")
    arm = inspect(ctx, owner)
    keys = n.s.nat.sequence(arm["layout"],ctx.keys)
    check(ctx.keys == keys, "worker order")
    fc = n.OBS.fc
    native = {k:row["ids"] for k,row in zip(w.f.KEYS,arm["rows"])}
    a = w.f.old.streams(fc, d.parent/w.RUNS["A"][0], w.RUNS["A"][1])
    b = w.f.old.streams(fc, d.parent/w.B[0], w.B[1])
    ba, na, bn = w.f.pair(a,b), w.f.pair(a,native), w.f.pair(native,b)
    cuts = ba["first_differences"]
    check(len(cuts) == 9 and all(cuts[k] == pos for k,pos in w.TARGET.items()), "old gate")
    touched = {k:dict(first=pos, through_first=native[k][:pos] == b[k][:pos],
                      complete=native[k] == b[k]) for k,pos in cuts.items()}
    ga = w.f.geometry(fc, owner/"Aobs")
    gb = w.f.geometry(fc, d.parent/w.B[0])
    check(ga and gb, "engine logs")
    info = w.f.engine(ga,gb)
    packets = {}
    for k in w.f.MEASURED:
        parts = []
        for root in (owner/"Aobs", d.parent/w.B[0]):
            sub = root/"client"/k
            receipt = fc.read(sub/"receipt.json")
            parts.append([len(e["token_ids"]) for e in receipt["events"] if e["token_ids"]])
        check(sum(parts[0]) == sum(parts[1]) == 512, "stream")
        packets[k] = parts[0] == parts[1]
    return dict(original=ba, native_vs_A=na, B_vs_native=bn, reproduction=touched,
                all_32_worker_starts_in_requested_order=True, geometry=info,
                equal_geometry=ga == gb, equal_packet_widths=sum(packets.values()),
                reproduced_through_first=sum(t["through_first"] for t in touched.values()),
                reproduced_512=sum(t["complete"] for t in touched.values()),
                reproduced_ids=native == b, numerical_gate_passed=False, causal_attribution=False,
                raw_B_has_no_worker_trace=True, free_pair=False, formal=False,
                timing_credit=False, state_equivalence=False)


def main():
    _, mode, root, *rest = sys.argv
    d = Path(root)
    ctx = prepare(d)
    frozen = plan(ctx,d)
    check(mode in ("plan","run","audit") and len(rest) == int(mode == "audit"), "usage")
    if mode == "plan":
        print(json.dumps(frozen, sort_keys=True))
        return
    check(frozen == json.loads((HOME/"plan.json").read_bytes()), "plan changed")
    if mode == "run":
        private(n.base.run, expected=expected)(ctx, "Aobs")
        return
    info = audit(ctx, d, Path(rest[0]))
    print(json.dumps(info, sort_keys=True))
    if not (info["reproduced_ids"] and info["equal_geometry"] and info["equal_packet_widths"] == 32):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

"""TP4 S138: asymmetric row pipeline with NZ Down only, versus S38.

This screen uses real mixed frames only. S33 found different BF16 results
at small Down heights. No global repack, no service entry or decode claim.
"""
from pathlib import Path
import trial131 as row
from trial131 import j, m, s, prev, HOME, check

MODE = "trial138"
NAMES = {"C": "goz", "Z": "goz_" + MODE}
PINS = {**row.PINS, "trial131.py": "0772faa951cfae882ac1939f57954c55f66387dca6efe48e8c29cdd2c461ac34"}


def down_only(original, src, names, width):
    check(width in (3584, 4096) and names == NAMES, "unexpected policy")
    fmt = original(src, names, width)
    keys = list(j.base.KEYS.values())
    protected = prev.extra(width)
    control = {k: 2 if k in protected else 29 for k in keys}
    check(fmt["actual"] == dict(C=control, Z=control) and not fmt["changes"]
          and fmt["captured"] == dict.fromkeys(keys, 2), "S38 control")
    fmt["actual"]["Z"] = dict(control, wd=29)
    fmt.update(changes=["wd"], packed=[k for k in keys if k == "wd" or control[k] == 29])
    return fmt


def pack(t, npu, d, entries, expected, shapes):
    meta = j.base.pack(t, npu, d, entries, expected, shapes)
    ctrl, test = (entries[arm][0] for arm in ("C", "Z"))
    check(meta["changes"] == ["wd"] and ctrl["wd"] is d["wd"]
          and test["wd"] is not ctrl["wd"] and "bands" not in test
          and all(ctrl[k] is test[k] for k in j.base.KEYS.values() if k != "wd"),
          "storage drift")
    return meta


def engine():
    for name, pin in PINS.items():
        check(not (HOME/name).is_symlink() and j.sha(HOME/name) == pin, "source " + name)
    check(all(Path(mod.__file__).resolve().parent == HOME
              for mod in (row, prev, s, s.base, s.front, s.stripes)), "import")
    programs = m.instantiate(row.programs, NAMES=NAMES)
    heights = m.instantiate(row.heights, NAMES=NAMES)
    widths = m.instantiate(row.widths, heights=heights)
    schedule = m.instantiate(row.schedule, heights=heights)
    tracer = m.instantiate(row.tracer, schedule=schedule, widths=widths)
    lib = m.instantiate(s.base.engine, MODE=MODE, NAMES=NAMES, programs=programs)()
    original, build, review = lib.spec, lib.configure, lib.review

    def spec(src, names, width):
        return down_only(original, src, names, width)

    def configure(previous, geom, formats, names, origin):
        cfg = build(previous, geom, formats, names, origin)
        check(cfg["threshold_both_clocks_ms"] == prev.FLOOR and cfg["stage"] == MODE, "protocol")
        cfg.pop("pin")
        cfg["sources"].update({**PINS, **{k: j.sha(HOME/k) for k in
                                       ("trial138.py", "trial138_owner.sh")}})
        work = {n: heights(arms["Z"]) for n, arms in cfg["layouts"].items()}
        cfg.update(ar_pieces={"C": 6, "Z": 6}, shape_policy138=work,
                   same_weights=False, same_logical_weights=True, extra_resident_band_bytes=0,
                   extra_down_bytes_per_edge=prev.DOWN, service_eligibility=False,
                   control="S38 GateUp/O/QKVZ NZ, Down and ordinary QKV ND",
                   format_variant="S131 rows plus mixed Down NZ only",
                   variants={a: j.identity([cfg["program_sha256"][a], names[a], cfg["sources"]])
                             for a in names})
        cfg["pin"] = j.identity(cfg)
        return cfg

    def read(out, cfg):
        doc = review(out, cfg)
        memory = doc["active_layouts"]
        check(doc["exact_chain_checks"] == 2272 and cfg["stage"] == MODE
              and doc["comparison"] == "goz_trial138_vs_goz"
              and cfg["extra_down_bytes_per_edge"] == 44564480
              and sum(prev.verify_gate(r) for r in doc["frames"]) == doc["passed_frames"],
              "incomplete comparison")
        check(len(memory) == 32 and all(r["formats"]["changes"] == ["wd"]
              and r["formats"]["actual"]["C"]["wd"] == 2
              and r["formats"]["actual"]["Z"]["wd"] == 29 for r in memory), "residency")
        doc.update(no_service_credit=True, service_eligibility=False, candidate=MODE,
                   screening_passed=doc["passed_frames"] == 4,
                   paired_prepared_bytes_range=[fn(x["prepared_bytes"] for x in memory)
                                                for fn in (min, max)])
        return doc

    lib.spec, lib.configure, lib.review = spec, configure, read
    lib.m = j.Proxy(lib.m, trace=tracer(), schedule=schedule)
    lib.kernels = m.instantiate(lib.kernels, m=lib.m, pack=pack)
    return lib


if __name__ == "__main__":
    m.instantiate(row.main, MODE=MODE, engine=engine)()

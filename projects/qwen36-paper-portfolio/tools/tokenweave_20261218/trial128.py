"""S128. S38 versus asymmetric paired bands with mixed-only Down/QKV NZ.

Use the S117 CLI. The cost of preparing extra copies is deliberately outside
the timed replay. Never install these copies in a service or use them at
decode shapes. Only the four pinned Q32 projection frames are in scope.
"""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

import trial117 as s
from trial117 import HOME, check, j, m

MODE = "trial128"
NAMES = {"C": "goz", "Z": "goz_" + MODE}
PINS = {
    "trial117.py": "c413c9f61b621c7433b2b6b6422deb60e30eb226ab0b64f9a155e7007cbee3a0",
    "trial117_owner.sh": "11b476d97439ccf6f67add6a1ec8e9eb87bcd91d4c3d1b4a7a79c287918af194",
}
# sed 's/trial117[.]py/trial128.py/g' trial117_owner.sh > trial128_owner.sh
OWNER = "8caca8661efcb6d2f8aa5c7513d55223a261207caf66a1442bb58663fca2a8ec"
FLOOR = 0.261
GAP = 6.708
BAND = 8704 * 5120 * 2
DOWN = 5120 * 4352 * 2
QKV = 3584 * 5120 * 2


def extra(width):
    check(width in (3584, 4096), "unsupported QKV width")
    return ["wd", "wq"] if width == 3584 else ["wd"]


def policy(original, src, names, width):
    fmt = original(src, names, width)
    keys = list(j.base.KEYS.values())
    added = extra(width)
    expected = {k: 2 if k in added else 29 for k in keys}
    check(names == NAMES and fmt["actual"] == dict(C=expected, Z=expected)
          and fmt["captured"] == dict.fromkeys(keys, 2), "S38 control")
    fmt["actual"]["Z"] = dict.fromkeys(keys, 29)
    fmt.update(changes=added, packed=keys)
    return fmt


def costs():
    # S38 applies to 63 O -> next Q edges. 47 end in QKVZ and 16 in QKV.
    # The conservative deployment scenario keeps the existing full NZ
    # GateUp and both protected ND parameters for decode and fallbacks.
    return dict(unit="bytes_per_rank", extra_bands_per_edge=BAND, extra_down_per_edge=DOWN,
                extra_qkv_per_3584_edge=QKV,
                incremental_vs_s38_by_width={"3584": BAND+DOWN+QKV, "4096": BAND+DOWN},
                hypothetical_all_edges={"bands": 63*BAND, "down": 63*DOWN,
                                        "qkv": 16*QKV, "total": 63*(BAND+DOWN)+16*QKV},
                measured_service_memory=False, preparation_timed=False)


def projected_budget(frames):
    # The two frames per width have different row counts and launch times.
    # This weighted sensitivity cannot predict an overlapped four-layer DAG.
    result = {}
    for key in ("wall", "device"):
        groups = {3584: [], 4096: []}
        for row in frames:
            width = 3584 if (row["layer"]+1) % 4 == 3 else 4096
            value = row["pairs"]["Z_vs_C"][key]["paired_ms_saved"]
            check(isfinite(value), "invalid median")
            groups[width].append(value)
        check(all(len(x) == 2 for x in groups.values()), "two frames per projection width")
        def weighted(fn):
            return 3*fn(groups[4096]) + fn(groups[3584])
        center = weighted(median)
        result[key] = dict(by_width_ms={str(w): median(xs) for w, xs in groups.items()},
                           weighted_ms=center, fraction_of_gap=center/GAP,
                           remaining_ms=GAP-center, low_ms=weighted(min), high_ms=weighted(max))
    return dict(gap_ms=GAP, count_by_width={"4096": 3, "3584": 1},
                clocks=result, measured_cycle=False, additive_to_communication=False,
                scope="Projection sensitivity only. Excludes packing and inter-layer interactions.")


def verify_gate(row):
    pair = row["pairs"]["Z_vs_C"]
    peaks = pair["regular_peak_bytes"]
    ok = peaks["Z"] <= peaks["C"]
    for clock in ("wall", "device"):
        rec = pair[clock]
        xs = rec["paired_ms"]
        check(len(xs) == 12 and all(isfinite(x) for x in xs)
              and median(xs) == rec["paired_ms_saved"], "paired samples")
        ok = (ok and median(xs) >= FLOOR and sum(x > 0 for x in xs) >= 7
              and min(median(xs[::2]), median(xs[1::2])) > 0)
    check(row["clear"]["Z"] is ok, "independent gate mismatch")
    return ok


def engine():
    for name, pin in PINS.items():
        check(not (HOME/name).is_symlink() and j.sha(HOME/name) == pin, "source " + name)
    check(Path(s.__file__).resolve() == HOME/"trial117.py", "wrong S117 import")
    schedule = m.instantiate(s.schedule, NAMES=NAMES)
    lib = m.instantiate(s.engine, MODE=MODE, NAMES=NAMES, schedule=schedule,
                        tracer=m.instantiate(s.tracer, schedule=schedule),
                        programs=m.instantiate(s.programs, NAMES=NAMES))()
    original, build, review = lib.spec, lib.configure, lib.review

    def spec(src, names, width):
        return policy(original, src, names, width)

    def configure(prev, geom, formats, names, origin):
        cfg = build(prev, geom, formats, names, origin)
        check(cfg["threshold_both_clocks_ms"] == FLOOR and cfg["extra_resident_band_bytes"] == BAND
              and cfg["ar_pieces"] == {"C": 6, "Z": 6} and cfg["stage"] == MODE, "protocol")
        owner = HOME/"trial128_owner.sh"
        check(not owner.is_symlink() and j.sha(owner) == OWNER, "S128 launcher")
        cfg.pop("pin")
        cfg["sources"].update({"trial128.py": j.sha(HOME/"trial128.py"), owner.name: OWNER})
        cfg.update(cost128=costs(), gap_per_four_layers_ms=GAP,
                   width_multiplicity={"3584": 1, "4096": 3}, service_eligibility=False,
                   format_variant="S38_vs_S117_plus_mixed_NZ_Down_and_ordinary_QKV",
                   variants={a: j.identity([cfg["program_sha256"][a], names[a], cfg["sources"]])
                             for a in names})
        cfg["pin"] = j.identity(cfg)
        return cfg

    def read(out, cfg):
        doc = review(out, cfg)
        check(doc["exact_chain_checks"] == 2272 and cfg["stage"] == MODE
              and doc["comparison"] == "goz_trial128_vs_goz"
              and cfg["cost128"] == costs() and cfg["gap_per_four_layers_ms"] == GAP
              and sum(verify_gate(row) for row in doc["frames"]) == doc["passed_frames"],
              "incomplete S128 comparison")
        # prepared_bytes is the observed net change for BOTH arms, including
        # their shared weights. Peak deltas inside paired bursts exclude it.
        memory = doc["active_layouts"]
        check(len(memory) == 32, "binding evidence")
        doc.update(no_service_credit=True, service_eligibility=False, candidate=MODE,
                   screening_passed=doc["passed_frames"] == 4,
                   sensitivity128=projected_budget(doc["frames"]),
                   paired_prepared_bytes_range=[fn(x["prepared_bytes"] for x in memory)
                                                for fn in (min, max)])
        return doc

    lib.spec, lib.configure, lib.review = spec, configure, read
    return lib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--pin")
    args = parser.parse_args()
    lib = engine()
    params = ("goz", MODE, args.screen)
    if args.out:
        check(args.pin and not args.results, "run needs frozen plan")
        lib.run(args.candidate, args.out, args.pin, *params)
        return
    check(bool(args.results) == bool(args.pin), "audit requires frozen plan")
    doc = (lib.audit(args.candidate, args.results, args.pin, *params) if args.results else
           lib.plan(args.candidate, *params)[0])
    print(json.dumps(doc, sort_keys=True, allow_nan=False))
    if args.results and not doc["screening_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

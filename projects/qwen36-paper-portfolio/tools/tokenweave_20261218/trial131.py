"""S131: TP4 mixed projection replay with the exact S38 resident weights.

C is the original S38 chain. Z uses S28's asymmetric three-way split, but
limits live GateUp and SwiGLU storage in pieces 1 and 2 by processing rows.
Keep every Down, SUM, AddNorm and Q projection whole within its piece.
No new weights, no kernel, no service. The launcher uses the S117 CLI.
"""
import argparse
import inspect
import json
from pathlib import Path

import trial128 as prev
from trial128 import HOME, check, j, m, s

MODE = "trial131"
NAMES = {"C": "goz", "Z": "goz_" + MODE}
PINS = {**s.PINS, **prev.PINS,
        "trial128.py": "cb608984671ebfe4d85ffdf6ef21a67078ebf43e05eeed079aa03f06b3c7adc1",
        "trial131_owner.sh": "85b98e1f822cc868eef0199727930e5203aceac9e356e91d3e955a5abddc1bbd"}
TILE = 1536
# Only slice an activation on its leading dimension. Both matmuls use
# exactly the full packed weight. No aliasing an output or splitting K.
ROWS = f'''            if i == 0:
                up = linear(h["value"], d["wup"])
                activation = t.ops.npu.npu_swiglu(up)
                del up
            else:
                up = linear(h["value"][:{TILE}], d["wup"])
                left = t.ops.npu.npu_swiglu(up)
                del up
                up = linear(h["value"][{TILE}:], d["wup"])
                right = t.ops.npu.npu_swiglu(up)
                del up
                activation = t.cat((left, right), dim=0)
                del left, right
            a = linear(activation, d["wd"])
            del activation'''


def programs(layout):
    # Use S117's certified selector, inverse and parent checks. Substitute
    # the row-only body before compilation, omitting the column-band path.
    generate = m.instantiate(s.programs, BANDS=ROWS, NAMES=NAMES)
    flows, pins, route, cut = generate(layout)
    del flows["Z"].striped_ffn
    check("striped_ffn" not in flows["Z"].compute.__code__.co_names, "column band path")
    return flows, pins, route, cut


def heights(cut):
    first, second, tail = cut["pieces"]
    check(cut["policy"] == NAMES["Z"] and (first, second) == (1152, 3072)
          and 2944 <= tail <= 3840 and tail % 2 == 0, "row geometry")
    return [[first], [TILE, second-TILE], [TILE, tail-TILE]]


def widths(cut, field):
    if cut["policy"] == "goz" or field not in ("up", "act"):
        return cut["pieces"]
    return [n for group in heights(cut) for n in group]


def schedule(cut):
    if cut["policy"] == "goz":
        return m.schedule(cut)
    ops = [[k, n] for n in cut["pieces"] for k in ("wo", "ar")]
    for n, group in zip(cut["pieces"], heights(cut)):
        ops.extend(["wup", x] for x in group)
        ops.extend([["wd", n], ["ar", n]])
    return ops + [["wq", n] for n in cut["pieces"]]


def tracer():
    # Independently compare all 11 logical fields to captured native BF16.
    # Only the rows of two temporary outputs are subdivided. The original
    # row map reconstructs them by concatenation before the inverse.
    source = m.edit(inspect.getsource(m.trace), '[len(p) for p in parts]==cut["pieces"]',
                    '[len(p) for p in parts]==widths(cut,key)')
    ns = dict(vars(m), schedule=schedule, widths=widths)
    exec(compile(source, "<trial131.trace>", "exec"), ns)
    return ns["trace"]


def pack(t, npu, d, entries, expected, shapes):
    meta = j.base.pack(t, npu, d, entries, expected, shapes)
    ctrl, test = (entries[arm][0] for arm in ("C", "Z"))
    check(meta["changes"] == [] and meta["actual"]["C"] == meta["actual"]["Z"]
          and all(ctrl[k] is test[k] for k in j.base.KEYS.values())
          and test["wd"] is d["wd"] and "bands" not in test, "unshared weights")
    return meta


def temporary_bytes(n):
    """Logical live tensors only, excluding workspaces, HCCL and recycling."""
    act = 4352 * 2
    whole = 3*n*act
    split = max(3*TILE, TILE+3*(n-TILE), 2*n)*act
    return dict(unsplit_gate_and_act=whole, split_gate_and_act=split,
                activation_concat_output=n*act)


def engine():
    for name, pin in PINS.items():
        check(not (HOME/name).is_symlink() and j.sha(HOME/name) == pin, "source " + name)
    check(all(Path(mod.__file__).resolve().parent == HOME
              for mod in (prev, s, s.base, s.front, s.stripes)), "import")
    lib = m.instantiate(s.base.engine, MODE=MODE, NAMES=NAMES, programs=programs)()
    build, review = lib.configure, lib.review

    def configure(prev_plan, geom, formats, names, origin):
        cfg = build(prev_plan, geom, formats, names, origin)
        check(cfg["threshold_both_clocks_ms"] == prev.FLOOR and cfg["same_weights"] is True
              and cfg["stage"] == MODE, "protocol")
        cfg.pop("pin")
        cfg["sources"].update({**PINS, "trial131.py": j.sha(HOME/"trial131.py")})
        work = {}
        for n, arms in cfg["layouts"].items():
            groups = heights(arms["Z"])
            work[n] = dict(gate_rows=groups, logical_temporaries_bytes=[
                temporary_bytes(sum(group)) for group in groups[1:]])
        cfg.update(ar_pieces={"C": 6, "Z": 6}, extra_resident_weight_bytes=0,
                   shape_policy131=work, gap_per_four_layers_ms=prev.GAP,
                   control="S38 shared GateUp/O/QKVZ NZ, Down and ordinary QKV ND",
                   format_variant="S38_shared_asymmetric_row_microbatches",
                   variants={a: j.identity([cfg["program_sha256"][a], names[a], cfg["sources"]])
                             for a in names})
        cfg["pin"] = j.identity(cfg)
        return cfg

    def read(out, cfg):
        doc = review(out, cfg)
        check(doc["exact_chain_checks"] == 2272 and cfg["stage"] == MODE
              and doc["comparison"] == "goz_trial131_vs_goz"
              and cfg["extra_resident_weight_bytes"] == 0 and cfg["same_weights"] is True
              and sum(prev.verify_gate(row) for row in doc["frames"]) == doc["passed_frames"],
              "incomplete S131 comparison")
        memory = doc["active_layouts"]
        check(len(memory) == 32 and all(not row["formats"]["changes"] and
              row["formats"]["actual"]["C"] == row["formats"]["actual"]["Z"]
              for row in memory), "residency evidence")
        doc.update(no_service_credit=True, service_eligibility=False, candidate=MODE,
                   screening_passed=doc["passed_frames"] == 4,
                   sensitivity131=prev.projected_budget(doc["frames"]),
                   paired_prepared_bytes_range=[fn(x["prepared_bytes"] for x in memory)
                                                for fn in (min, max)])
        return doc

    lib.configure, lib.review = configure, read
    lib.m = j.Proxy(lib.m, trace=tracer(), schedule=schedule)
    lib.kernels = m.instantiate(lib.kernels, m=lib.m, pack=pack)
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

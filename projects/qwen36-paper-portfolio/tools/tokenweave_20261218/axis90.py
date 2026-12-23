"""ALT on TokenWeave S38. Swap only the physical NZ orientation at load time.

C and Z execute exactly the same program and preserve the original BA order.
This is a TP4 replay on captured mixed frames, not a server A/B measurement.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from types import ModuleType

HOME = Path(__file__).resolve().parent
JOINT = "abe0c54f3ed3b909afa8006d5fd3e8ea325d0d9bcbc241e2ff866aabe7856249"
OWNER = "b723a285438f0072cdfc1ce15f121f8c8bd062f0cf7617475296311eaecec540"
MODE = "axis90"
NAMES = {"C": "goz", "Z": "goz_"+MODE}


def parent():
    # Execute only a private module. The separate S41 directory is not on
    # sys.path. S41 checks the original chain and selective layout sources.
    root = Path(os.environ.get("Q38_AXIS90_PARENT", HOME))
    if root.is_symlink() or not root.is_dir():
        raise ValueError("S41 directory")
    for name, pin in (("joint41_owner.sh", OWNER), ("joint41.py", JOINT)):
        path = root/name
        if not path.is_file() or path.is_symlink():
            raise ValueError("missing "+name)
        body = path.read_bytes()
        if sha256(body).hexdigest() != pin:
            raise ValueError("wrong "+name)
    mod = ModuleType("axis90_joint")
    mod.__file__ = str(path.resolve())
    exec(compile(body, mod.__file__, "exec"), vars(mod))
    return mod


j = parent()
m, check = j.m, j.check


def view_spec(shape):
    n, k = shape
    return dict(shape=[n, k], backing=[k, n], stride=[1, n], format=29,
                bytes=2*n*k, aliases_backing=True, bf16_equal=True)


def transpose(t, npu, w, control):
    """Use a K by N physical NZ matrix. No transpose or cast inside timed calls."""
    p = npu.npu_format_cast(w.t().contiguous(), 29)
    z = p.t()
    fmt = lambda x: int(npu.get_npu_format(x))
    desc = view_spec(w.shape)
    check(w.ndim == 2 and w.dtype == control.dtype == p.dtype == z.dtype == t.bfloat16
          and w.device == control.device == p.device == z.device
          and (fmt(w), fmt(control), fmt(p), fmt(z)) == (2, 29, 29, 29)
          and w.shape == control.shape == z.shape and list(p.shape) == desc["backing"]
          and w.is_contiguous() and control.is_contiguous() and p.is_contiguous()
          and not z.is_contiguous() and list(z.stride()) == desc["stride"]
          and z.data_ptr() == p.data_ptr() and z.storage_offset() == p.storage_offset() == 0
          and len({w.data_ptr(), control.data_ptr(), p.data_ptr()}) == 3, "bad NZ view")
    restored = npu.npu_format_cast(p, 2)
    check(fmt(restored) == 2 and restored.dtype == w.dtype and restored.shape == p.shape
          and t.equal(restored.t().contiguous().view(t.int16), w.view(t.int16)), "K-major drift")
    return z, desc


def engine():
    for mod, name, pin in ((j.base, "chain32.py", j.PARENT), (m, "mix27.py", j.MIX),
                           (j.select37, "select37.py", j.POLICY)):
        path = j.HERE/name
        check(not path.is_symlink() and Path(mod.__file__).resolve() == path and
              j.sha(path) == pin, "wrong parent "+name)
    check(j.select37.HERE == j.HERE and j.base.z.MODE == "Z", "export Q38_TILE28=Z")
    raw = j.select37.render("chain", (j.HERE/"chain32.py").read_bytes()).decode()
    # Both arms have NZ. Only the candidate has transposed backing. The
    # parent's standard pack and roundtrip validate the common C weights.
    raw = m.edit(raw, 'logical_copy_bytes=sum(d[k].numel()', 'logical_copy_bytes=2*sum(d[k].numel()')
    raw = m.edit(raw, 'roundtrips=len(expected["packed"])', 'roundtrips=2*len(expected["packed"])')
    raw = m.edit(raw, 'measured["roundtrips"]==len(s["packed"])',
                 'measured["roundtrips"]==2*len(s["packed"])')
    raw = m.edit(raw, 'measured["logical_copy_bytes"]==copies',
                 'measured["logical_copy_bytes"]==2*copies')
    raw = m.edit(raw, 'measured["prepared_bytes"]>=0', 'measured["prepared_bytes"]>=2*copies')
    lib = ModuleType("axis90_chain")
    lib.__file__ = str(j.HERE/"chain32.py")
    lib.weights = j.select37.weights
    exec(compile(raw, lib.__file__, "exec"), vars(lib))
    original_spec, configure, original_pack = lib.spec, lib.configure, lib.pack

    def choices(control, which):
        check((control, which) == ("goz", MODE), "variant")
        return NAMES.copy()

    def spec(src, policies, width):
        check(policies == NAMES, "unexpected policy")
        s = original_spec(src, dict(C="c", Z="goz"), width)
        s["actual"]["C"] = dict(s["actual"]["Z"])
        s["changes"] = list(s["packed"])
        s["axis"] = list(s["packed"])
        return s

    def pack(t, npu, d, entries, expected, shapes):
        common = {k: v for k, v in expected.items() if k != "axis"}
        common["changes"] = []
        check(original_pack(t, npu, d, entries, common, shapes) == common, "S38 control")
        c, z = (entries[a][0] for a in lib.ARMS)
        changed = []
        for k in lib.KEYS.values():
            check(c[k] is z[k], "layout already changed")
            if k in expected["axis"]:
                z[k], desc = transpose(t, npu, d[k], c[k])
                check(desc == view_spec(shapes[k]), "geometry changed")
                changed.append(k)
            else:
                check(z[k] is d[k], "unselected matrix changed")
        check(changed == expected["changes"] == expected["axis"] == expected["packed"],
              "transposed role mismatch")
        return dict(common, changes=changed, axis=changed)

    def build(prev, geom, formats, policies, origin):
        cfg = configure(prev, geom, formats, policies, origin)
        extra = {f: j.sha(HOME/f) for f in ("axis90.py", "axis90_owner.sh")}
        extra.update({"joint41.py": JOINT, "joint41_owner.sh": OWNER})
        cfg["sources"].update(extra)
        axes = {}
        for step, layer, n in geom:
            shapes = lib.runner.tw_inputs.shapes(n, layer)
            rows = formats[str(step)]
            check(len(rows) == 4 and all(s == rows[0] for s in rows), "rank layout")
            axes[str(step)] = {k: view_spec(shapes[k]) for k in rows[0]["axis"]}
        cfg.update(stage=MODE, mode=MODE, parent_plan=cfg.pop("pin"), axes=axes,
                   same_weights=False, same_logical_values=True, ar_pieces=6,
                   inner_timing_events=False, control="C with S38 selective NZ",
                   scope="TP4 Q32 mixed projection chain only, both arms resident",
                   variants={a: j.identity([cfg["parent_core_sha256"], x, cfg["sources"]])
                             for a, x in NAMES.items()})
        cfg["pin"] = j.identity(cfg)
        return cfg

    lib.choices, lib.spec, lib.pack, lib.configure = choices, spec, pack, build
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
    if not args.results:
        doc = lib.plan(args.candidate, *params)[0]
    else:
        doc = lib.audit(args.candidate, args.results, args.pin, *params)
        check(doc["exact_chain_checks"] == 2272 and doc["config"]["stage"] == "axis90"
              and doc["comparison"] == "goz_axis90_vs_goz", "incomplete S90 comparison")
        doc.update(no_service_credit=True, candidate=MODE, screening_passed=doc["passed_frames"] == 4)
    print(json.dumps(doc, sort_keys=True, allow_nan=False))
    if args.results and not doc["screening_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

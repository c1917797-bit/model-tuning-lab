"""S63 Q32 TP4 screen. Use span63_owner.sh under the original MAIN contract.

Both arms restore logical norm2 and Q, and compute the same full BA only
for GDN. No GDN state, Attention, model timing, or online admission credit.
"""
import argparse
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
from types import ModuleType

HOME = Path(__file__).resolve().parent
JOINT = "abe0c54f3ed3b909afa8006d5fd3e8ea325d0d9bcbc241e2ff866aabe7856249"
OWNER = "b723a285438f0072cdfc1ce15f121f8c8bd062f0cf7617475296311eaecec540"
NORM = "cb3bba2eeb4937e299e6f8b8ec76298f37f420d357fd3226d78d9e57cea2505e"
INDEX = "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df"
MODE = "bridge63"
NAMES = dict(C="goz", Z="goz_"+MODE)
# S24 frozen tensors and exp-20261222-tokenweave-state-and-issue.next_BA_preflight
WEIGHTS = {
    4: dict(b="e1d8a7f55cafc92896ce201c096d21832cd1cac88c1be75980598f5d78ab82c0",
             a="5bd456397980252e77eca90d6972236812e77fef153375b2f1d61fe12936c95a"),
    8: dict(b="e8327e7163c1a2c9db724430e60f9f886cfe09b4364cdfe7dcb34e323f89eba9",
             a="e765660f9b905ede2a752fc05019cfee1a8cc80fd07fccac8515981934c996c8"),
    20: dict(b="43e268d39de515b9d24732ce98db3ea18d62aa4870f40fc5fc57397f6a7b3d5e",
             a="b8b86988aed15e54babb9902665d75143a3f44b319af16f7232d36773bc308a2"),
    24: dict(b="428b899782d500663b5073c47a0e53182dc1ab1fb2296d937f580d02514f149e",
             a="4e4dcc8ffe1dfee5481c6982defb34a9ce89eedbc7f185475d5ba383cf573acb"),
}
RANKS = {
    "4": [
        "9de96f309bc2dcc43a205e7f8d00516ecad69da980b7c8ec035473ff9c2cc683",
        "c48363756132c1783d50cc0e452956c51c040aa3917439b5298a180ddbffff14",
        "33d9f788bf834b5899e798283a8ee03b1d32e52790f2b284211465d275ec932a",
        "6c9e64d682dbf3363e1c33c5935f016ca0be098da6c86924d5f75ab3b9f47ef3"],
    "8": [
        "cd8f44b479b6fd7f4614fab197a6bf74890fd862cdbc287770827d83db1b7e03",
        "ab558675d5be8cb175ac4cb8648095fcb3a96a10caaf3b5570f5b9a6f8691867",
        "33a6e06cc38c82df42f348370982e0064e4e3cab12e940f44005dffc4f8a3e5a",
        "77440739db74cc5c26068257102c543286f4b16a4b918142db7f5502eb5232b2"],
    "20": [
        "da196b17e99c39434a484bfc40670c32861b3c15ae74eade6de74e8f98fef614",
        "c08d1057198aa8ed20c28f8eae03eeb1637c81dd3c41bae9fb4e17f96bf08507",
        "d650556343edf8bf1b61941267f5cf06c66b5d50aeea80bb4a4f4ba5dd8765b2",
        "eb2f190358889216a4657b1250b2ca1112f072ceb361be6d7b2c1cca68983eca"],
    "24": [
        "1ca845b4ca7ae86b81860dcef477c75b3644b7ed0b33698f8f59ddac869fc1d9",
        "f9eda98b6d7abf6c40365d9aa42a9aba3962acaa37aaad31e5ed4d221610e615",
        "fc981b8ac0db1f5bbde9fe82195e4eaaa4e4f7fd4b2432098edad4eba4957258",
        "c51a119e5be099958d2d3c6f57d51dfe51c853112a91f93cc6ebe478149f9ba9"],
}


def load(name, env, pin):
    root = Path(os.environ.get(env, HOME))
    path = root/(name+".py")
    if root.is_symlink() or not path.is_file() or path.is_symlink():
        raise ValueError("invalid input "+name)
    body = path.read_bytes()
    if sha256(body).hexdigest() != pin:
        raise ValueError("wrong parent "+name)
    mod = ModuleType("span63_"+name)
    mod.__file__ = str(path.resolve())
    exec(compile(body, mod.__file__, "exec"), vars(mod))
    return mod


j = load("joint41", "Q38_SPAN63_PARENT", JOINT)
ba = load("norm24", "Q38_SPAN63_NORM", NORM)
m, check, clone = j.m, j.check, j.m.instantiate
check(ba.INDEX == INDEX and ba.PINS == {k: WEIGHTS[k] for k in (4, 20)}, "S24 BA drift")
check(j.sha(j.HOME/"joint41_owner.sh") == OWNER and
      not (j.HOME/"joint41_owner.sh").is_symlink(), "S41 owner drift")


def manifest(held):
    # Holdout tensors are not opened for the first screen.
    layers = (8, 24) if held else (4, 20)
    pins = {k: WEIGHTS[k] for k in layers}
    weights = clone(ba.load_weights, PINS=pins)()
    doc = ba.manifest(weights)
    check(doc["weight_format"] == 2 and doc["rank_sha256"] ==
          {str(k): RANKS[str(k)] for k in layers}, "BA shard or format")
    return dict(doc, tensors={str(k): v for k, v in pins.items()},
                reconstructed=True, captured=False, serving_format_verified=False)


def device(t, rank, layer, d, cfg):
    # S24's loader checks index, exact BF16 ranges, non-interleaved B/A
    # partition and actual device format/round trip independently of C and Z.
    raw = clone(ba.load_weights, PINS={layer: WEIGHTS[layer]})()
    pin = cfg["ba_weights"]["rank_sha256"][str(layer)][rank]
    check(sha256(raw[layer][rank]).hexdigest() == pin and ba.fmt() == 2, "wrong BA rank")
    w = clone(ba.device_weight, load_weights=lambda: raw)(t, rank, layer, d["x"].device)
    check(w.dtype == t.bfloat16 and w.device == d["x"].device and tuple(w.shape) == (24, 5120)
          and w.is_contiguous(), "BA device load")
    return w


def schedule(cut):
    pieces = cut["pieces"]
    n = sum(pieces)
    check(cut["policy"] in NAMES.values() and pieces[0] == pieces[1] and min(pieces) > 0,
          "S63 policy or pieces")
    ops = [[k, size] for group in (("wo", "ar"), ("wup", "act", "wd", "ar"), ("wq",))
           for size in pieces for k in group]
    check([x for x in ops if x[0] != "act"] == m.schedule(cut), "projection order")
    moved = cut["policy"] == NAMES["Z"]
    norm = [["norm2_side" if moved else "norm2_main", n]]
    gate = [["wba_side" if moved else "wba_main", n]] if cut["ba_layer"] else []
    q = [["q_main", n]]
    if moved:
        return ops[:-3]+norm+gate+ops[-3:]+q
    return ops+norm+q+gate


def tracer():
    # Keep mix27.trace's eleven logical checks and the six real reductions.
    # Trace the two actual cats, their streams, and the identity of BA's
    # logical input. Only this untimed pass wraps dispatch.
    trace = inspect.getsource(m.trace)
    trace = m.edit(trace, "    def linear(x,w):", '''    main=t.npu.current_stream()
    check(stream is not None and stream!=main, "independent communication stream")
    restored=[]
    def lane():
        s=t.npu.current_stream()
        check(s==stream or s==main,"unexpected stream")
        return "side" if s==stream else "main"
    def merge(parts,dim=0):
        check(dim==0 and len(parts)==len(cut["logical"])==36 and len(restored)<2,"logical merge")
        y=t.cat(parts,dim=dim)
        restored.append(y)
        calls.append([("norm2_" if len(restored)==1 else "q_")+lane(),len(y)])
        return y
    def linear(x,w):
        if w is d["wba"] and w is not None:
            check(restored and x is restored[0] and len(x)==sum(cut["pieces"]),"BA input")
            calls.append(["wba_"+lane(),len(x)])
            return t.nn.functional.linear(x,w)
        check(lane()=="main","projection stream")''')
    trace = m.edit(trace, '        fields["act"].append(y)',
                   '        calls.append(["act",len(y)])\n        fields["act"].append(y)')
    trace = m.edit(trace, '        y=ar(x.clone())',
                   '        check(lane()=="side","HCCL stream")\n        y=ar(x.clone())')
    trace = m.edit(trace, "proxy=replay.Proxy(t,nn=", "proxy=replay.Proxy(t,cat=merge,nn=")
    trace = m.edit(trace, '    bad=runner.failed(t,ref,d,replay.ALL_FIELDS)',
                   '''    check(out["norm2"] is restored[0] and out["q"] is restored[1],"logical output alias")
    keys=tuple(replay.ALL_FIELDS)+(("ba",) if cut["ba_layer"] else ())
    bad=runner.failed(t,ref,d,keys)''')
    env = dict(vars(m), schedule=schedule)
    exec(compile(trace, "<span63.trace>", "exec"), env)
    return env["trace"]


def stamp(cfg, rank, layer):
    if layer+1 not in WEIGHTS:
        return dict(layer=layer+1, consumer="attention", weight=None)
    return dict(layer=layer+1, consumer="gdn", weight=cfg["ba_weights"]["rank_sha256"][str(layer+1)][rank],
                shape=[24, 5120], order=["b", "a"], fmt=2, roundtrip=True)


def attach(fn, cfg, layer, rank, info, timed):
    original = fn.__globals__["bind"]
    gdn = layer+1 in WEIGHTS

    def execute(t, dist, d, stream, norm):
        check("ba" not in d and "wba" not in d, "unexpected captured BA")
        data = dict(d)
        fields = tuple(m.FIELDS)+(("ba",) if gdn else ())
        verified = []

        def bind(*args):
            result = original(*args)
            entries = result[3]
            w = device(t, rank, layer+1, data, cfg) if gdn else None
            # Keep the independent reference entirely out of the computation
            # state. Both arms share exactly one device weight.
            for arm in NAMES:
                state = entries[arm][0]
                check("ba" not in state and "wba" not in state, "unexpected BA state")
                state["wba"] = w
            data["wba"] = w
            if gdn:
                data["ba"] = t.nn.functional.linear(data["norm2"], w)
                t.npu.synchronize()
            info["consumer63"] = stamp(cfg, rank, layer)
            return result

        def failed(t, out, ref, keys):
            check(tuple(keys) == fields, "timed coverage")
            bad = m.runner.failed(t, out, ref, keys)
            verified.append(not bad)
            return bad

        runner = j.Proxy(m.runner, failed=failed)
        row = clone(fn, bind=bind, FIELDS=fields, runner=runner)(t, dist, data, stream, norm)
        if row.get("complete"):
            count = 2*(m.BURST+m.N) if timed else 2
            check(not timed or verified == [True]*count, "missing timed checks")
            info["ba_checks"] = count if gdn else 0
        return row
    return execute


def engine():
    import bridge63 as bridge
    check(Path(bridge.__file__).resolve() == HOME/"bridge63.py" and bridge.m is m and bridge.MODE == MODE,
          "S63 runtime binding")
    j.MODES, j.programs, j.schedule, j.tracer = (MODE,), bridge.programs, schedule, tracer
    lib = j.engine(MODE)
    configure, kernels, review = lib.configure, lib.kernels, lib.review

    def build(prev, geom, formats, policies, origin):
        check(policies == NAMES and len({r for _, _, r in geom}) == 4, "ambiguous handoff frame")
        check([(s, l) for s, l, _ in geom] == (lib.held.HOLD if origin is not None
              else [(s, l) for s, l, _ in lib.held.SCREEN]), "screen identity")
        cfg = configure(prev, geom, formats, policies, origin)
        check(cfg["same_weights"] is True and cfg["ba_logical"] is True and cfg["ar_pieces"] == 6
              and cfg["threshold_both_clocks_ms"] == .261 and
              cfg["gate"] == dict(wins=7, positive_median_by_order=True, no_regular_peak_growth=True),
              "frozen protocol")
        actual = None
        for step, layer, n in geom:
            layouts = cfg["layouts"][str(n)]
            pins = bridge.sources(layouts["C"])
            check((actual is None or actual == pins) and pins["Z"] == cfg["program_sha256"]["Z"]
                  and pins["C"] != cfg["parent_core_sha256"], "bridge source or control")
            actual = pins
            for cut in layouts.values():
                cut["ba_layer"] = layer+1 if layer+1 in WEIGHTS else None
        for name in ("span63.py", "bridge63.py", "span63_owner.sh"):
            check((HOME/name).is_file() and not (HOME/name).is_symlink(), "invalid S63 helper")
            cfg["sources"][name] = j.sha(HOME/name)
        cfg["sources"]["norm24.py"] = NORM
        cfg.update(stage="span63", joint_plan=cfg.pop("pin"), ba_executed=True,
                   ba_weights=manifest(origin is not None), effective_program_sha256=actual,
                   variants={a: j.identity([actual[a], policy, cfg["sources"]])
                             for a, policy in NAMES.items()},
                   stored_outputs_used_for_inference=False, unchanged_mlp_order=True,
                   scope="Q32 TP4 projection and BA screen only, no Attention or GDN state execution",
                   control="join25.C plus logical full BA on GDN frames, S38 weights on both arms")
        cfg["pin"] = j.identity(cfg)
        return cfg

    def frame(cfg, geom, step, rank, info):
        layer, = [l for s, l, _ in geom if s == step]
        pre, time = kernels(cfg, geom, step, rank, info)
        return attach(pre, cfg, layer, rank, info, False), attach(time, cfg, layer, rank, info, True)

    def verify(out, cfg):
        report = review(out, cfg)
        check(cfg["stage"] == "span63" and report["exact_chain_checks"] == 2272 and
              report["comparison"] == "goz_bridge63_vs_goz", "parent review")
        # The S41 reader has already checked all paired orders, peaks, both
        # clocks, per-rank field failures, measured counts and untimed calls.
        checked = [0, 0]
        for i, row in enumerate(report["active_layouts"]):
            rank, slot = divmod(i, 8)
            step, layer, _ = cfg["geometry"][slot % 4]
            target = stamp(cfg, rank, layer)
            count = (2 if slot < 4 else 2*(m.BURST+m.N)) if target["weight"] else 0
            check(row["consumer63"] == target and row["step"] == step and row["rank"] == rank
                  and row["ba_checks"] == count, "BA rank or evidence")
            checked[int(slot >= 4)] += count
        check(len(report["active_layouts"]) == 32 and checked == [16, 320], "BA coverage")
        report.update(no_service_credit=True, candidate=MODE, screening_passed=report["passed_frames"] == 4,
                      ba_bf16_checks=dict(preflight=16, retained=96, timed_tail=224),
                      exact_ba_checks=sum(checked), exact_chain_and_ba_checks=2272+sum(checked),
                      ba_reference="linear(captured logical norm2, independent checkpoint TP4 B/A)",
                      ba_output_captured=False, attention_executed=False, recurrence_executed=False)
        return report
    lib.configure, lib.kernels, lib.review = build, frame, verify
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

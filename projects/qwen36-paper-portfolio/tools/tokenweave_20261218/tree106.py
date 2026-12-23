"""S106. Offline Q64 comparison on the original evidence host.

Place first57.py, admission103.py, tree_path23.py beside this reader.
Run python3 -B tree106.py D. No network, accelerator, service or output file.
Exit 0 certifies readback, not a numerical or performance pass.
"""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

import admission103 as a
import first57 as f
from first57 import need, pinned


HERE = Path(__file__).resolve().parent
S103 = "tw103-verify.NdRYl0dE"
PIN = "ec8099c2816d7db126b01c0e50ce4fc37e9dbcd6b92f6dee1cd045c9a739fa41"
METRICS = ("rows", "first_difference_input", "first_difference_local_projection",
           "first_difference_all_reduce", "first_difference_equal", "matched_gemm",
           "same_tree_same_output", "same_tree_other_output", "other_tree_same_output",
           "other_tree_other_output", "different_zone_same_tree", "split_preserves_signature",
           "split_changes_signature")


def load(d):
    # Bind the original admission verdict before reading any extra arms.
    original = pinned(d/S103/"report.json", PIN)
    pinned(Path(a.__file__), "38bdc5d0809fe0dd5fb6d03ba6f9e08ae6703c07286dc503343ea42737494939")
    pinned(Path(f.__file__), "5571f9e87aaa1f67b9d3983e2155ca0bdff967de29de53a7539ca730adec5bcf")
    left, right, sealed = a.reports(d)
    p, obs = f.readers(d/"tw19wd", d/"tw22paper")
    path = d/f.W/"state38.py"
    pinned(path, "27a42eda51a97c1485c0bea3d45f8104c5cae670e332d523c0919cf50a976540")
    sys.path.insert(0, str(path.parent))
    import state38
    need(Path(state38.__file__).resolve() == path, "reader origin")
    path = HERE/"tree_path23.py"
    pinned(path, "fdbee9abd033fa542a1cf2ce620d769488441c86d9854abea1248fb2643f1261")
    spec = importlib.util.spec_from_file_location("tree_path23", path)
    trees = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trees)
    need(trees.probe is p, "tree probe origin")
    classes = trees.load_trees(d/"tw22route")
    native = a.reopen(d, f.BIND["native38"], a.SOURCES[0], left, p, obs)
    candidate = a.reopen(d, a.B, a.SOURCES[1], right, p, obs)
    rebuilt = a.report(native, candidate, state38, sealed)
    encoded = json.dumps(rebuilt, sort_keys=True, allow_nan=False, separators=(",", ":"))
    need((encoded+"\n").encode() == original and rebuilt["aggregate"]["exact_512"] == 5,
         "S103 report drift")
    control = f.reopen(d, "native27", p, obs)
    return trees, classes, control, native, candidate


def panel(counts):
    c = Counter(counts)
    need(c["matched_gemm"] == sum(c[k] for k in METRICS[6:10])
         and c["rows"] == sum(c[k] for k in METRICS[1:5])
         and c["first_difference_all_reduce"] == c["same_tree_other_output"]+c["other_tree_other_output"],
         "tree table coverage")
    return {k: c[k] for k in METRICS}


def pair(trees, classes, x, y):
    first = {k: f.first_difference(x.rows[k], y.rows[k]) for k in f.MEASURED}
    different = {k for k in first if first[k] is not None}
    flips = {k for k in first if first[k] == 1}
    record = trees.compare_rows(x.proj, y.proj, f.MEASURED, classes, different, flips)
    counts = record["counts"]
    need(counts["first"]["rows"] == 32 and counts["all"]["rows"] == 384, "anchor coverage")
    return dict(exact_512=32-len(different), first_output_flips=sorted(flips),
                all=panel(counts["all"]), at_zero=panel(counts["first"]),
                requests_with_reduction_difference=record["requests_with_all_reduce_difference"])


def witness(trees, classes, x, y):
    # Compare one logical request/position with a previously free native.
    if x["inputs"] != y["inputs"] or x["local_sums"] != y["local_sums"]:
        return "prior_difference"
    same = trees.signature(x["loc"], classes) == trees.signature(y["loc"], classes)
    if same:
        return "same_tree_same_output" if x["reduced"] == y["reduced"] else "same_tree_other_output"
    return "other_tree_same_output" if x["reduced"] == y["reduced"] else "other_tree_other_output"


def compare(trees, classes, control, native, candidate):
    arms = control, native, candidate
    need(all(len({s.first[k]["prompt"] for s in arms}) == len({s.rows[k]["cached"] for s in arms}) == 1
             for k in f.KEYS), "request or APC drift")
    aa = pair(trees, classes, control, native)
    ab = pair(trees, classes, native, candidate)
    alternate = pair(trees, classes, control, candidate)
    evidence = {k: Counter() for k in ("all", "at_zero")}
    split = Counter()
    conflicts = []
    for key in f.MEASURED:
        for pos in f.ANCHORS:
            c, n, b = [s.proj[key, pos] for s in arms]
            loc = b["loc"]
            status = witness(trees, classes, n, b)
            other = witness(trees, classes, c, b)
            if loc["split"]:
                # The unsplit logical width is conditional. No native launch
                # was made with B's schedule and this hypothetical row count.
                whole = dict(loc, local=loc["row"], length=loc["total"])
                changed = trees.signature(whole, classes) != trees.signature(loc, classes)
                split["changed" if changed else "preserved"] += 1
                if changed:
                    conflicts.append([key, pos, "split_model"])
            for name, result in (("native38", status), ("native27", other)):
                if result == "same_tree_other_output":
                    conflicts.append([key, pos, name])
            for group in (("all", "at_zero") if pos == 0 else ("all",)):
                totals = evidence[group]
                totals["anchors"] += 1
                matched = "same_tree_same_output" in (status, other)
                totals["either_free_native_same_input_local_tree_output"] += matched
                if status in ("same_tree_other_output", "other_tree_other_output"):
                    totals["native38_B_reduction_differences"] += 1
                    totals["of_those_native27_"+other] += 1
                    totals["of_those_native27_same_input_local_output"] += other in (
                        "same_tree_same_output", "other_tree_same_output")
    for group, totals in evidence.items():
        need(totals["anchors"] == ab[group]["rows"]
             and totals["native38_B_reduction_differences"] == ab[group]["first_difference_all_reduce"],
             "independent mismatch count")
    need(split["preserved"] == ab["all"]["split_preserves_signature"]
         and split["changed"] == ab["all"]["split_changes_signature"], "split cross-check")
    return dict(diagnostic_only=True, formal=False, numerical_gate_passed=False, performance_credit=False,
                causal_attribution=False, s71_original_exit=1, s71_diagnosis_exit=2, s103_reproduced=True,
                model="S22 TP4 K64 held-out tree classes. Predicted equivalence, no HCCL trace.",
                scope="12 sparse layer 0 O anchors per request. Output in tree tables is the reduced row.",
                controls="A27 and A38 are distinct native observations. No ordered replay or mixed answer.",
                limits="No S53 timing or inference about full KV, GDN state or causes of token changes.",
                native27_native38=aa, native38_B71=ab, native27_B71=alternate,
                B71_free_native_witness=evidence,
                B71_split_vs_unsplit_logical_width=dict(preserved=split["preserved"], changed=split["changed"]),
                contradiction_count=len(conflicts), contradiction_examples=conflicts[:8])


def run(d):
    result = compare(*load(d))
    aa, ab = result["native27_native38"], result["native38_B71"]
    need((aa["exact_512"], aa["at_zero"]["first_difference_all_reduce"]) == (4, 25)
         and (ab["exact_512"], ab["at_zero"]["first_difference_all_reduce"]) == (5, 28),
         "historical checks")
    return result


def main():
    try:
        need(len(sys.argv) == 2, "one evidence root required")
        out = run(Path(sys.argv[1]).resolve(strict=True))
        print(json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")))
        return 0
    except Exception as exc:
        trace = exc.__traceback__
        while trace.tb_next:
            trace = trace.tb_next
        print(json.dumps(dict(status="incomplete_evidence", formal=False, error=type(exc).__name__,
                              line=trace.tb_lineno, source=Path(trace.tb_frame.f_code.co_filename).name)))
        return 3


if __name__ == "__main__":
    raise SystemExit(main())

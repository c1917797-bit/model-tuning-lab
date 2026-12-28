"""Read the pinned S205/S206/S227 Git evidence for q38_weave 0.2.0 without an NPU.

Only the delivery thresholds are reapplied. The original task scoring, item
regressions and full-sequence disagreements remain in the output.
"""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[4]
WHEEL = "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"
PACKAGE = "projects/qwen36-paper-portfolio/plugin/q38_weave/wheels/q38_weave-0.2.0-py3-none-any.whl"
FORMAL32 = "exp-20261226-tokenweave-q32-r3"
FORMAL = "exp-20261226-tokenweave-both-formal"
QA = "exp-20261227-tokenweave-full-qa"
SUMMARY = "4e1687465c52ed974e07a7ae5c485f8210e69d818917fb3cb387c1d3eb645fa5"
REPORT = {32: "fe15c4735955e292d0f95063eb22697c121ae466440c30e47d62ca04224bf0e8",
          64: "6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c"}
REVIEW = {32: "012610dc8e63a021281274b181b56b5cabf3ecb1cbb6bfe75b94d2750cf9669e",
          64: "b806ecc04a5233e37d1f74405fc0db1203fdaf3558aaa1347165817429b0663f"}
COUNTS = {"GSM8K": 1319, "HumanEval": 164, "MMLU": 14042}
LATENCIES = ("ttft_ms", "tpot_ms", "e2e_ms")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(record):
    # plan160.save and quality227 both wrote one sorted JSON line on yyp.
    return sha256((json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode()).hexdigest()


def read(root, name):
    doc = json.loads((root / ".agents/experiments" / (name + ".yaml")).read_text(encoding="utf-8"))
    check(doc["id"] == name and doc["wheel"] == WHEEL, "experiment or wheel")
    return doc


def accuracy(a, b, count):
    check(all(type(x) is int for x in (a, b, count)) and 0 < a <= count and 0 <= b <= count,
          "invalid correct counts or undefined reference")
    loss = 100 * (a - b)
    return dict(relative_loss_pct=loss / a, loss_pp=loss / count, below_one_percent=loss < a)


def task(row, count):
    a, b = row["baseline"], row["candidate"]
    lost, gained, exact = row["lost"], row["gained"], row["exact"]
    score = accuracy(a, b, count)
    check(row["count"] == count and len(set(lost)) == len(lost) <= a and
          0 <= gained <= count - a and b == a - len(lost) + gained and
          0 <= exact <= count - len(lost) - gained and row["ids_exact"] == (exact == count),
          "task coverage or paired counts")
    for key in ("relative_loss_pct", "loss_pp"):
        check(isclose(score[key], row[key], abs_tol=1e-12), "archived score")
    return dict(score, count=count, baseline=a, candidate=b, exact=exact, gained=gained,
                lost=lost, lost_of_baseline_correct_pct=100 * len(lost) / a,
                no_item_regression=not lost, ids_exact=exact == count)


def timing(k, owner, formal, bound):
    row = deepcopy(owner[f"q{k}"])
    check(row["profile"] == k and row["qualification"] == formal["queue"]["proofs"][str(k)]
          and len(row["pairs"]) == len(row["rounds"]) == len(row["free_schedule"]) == 3,
          "three qualified rounds")
    services = [s for pair in row["pairs"] for s in pair]
    for key in ("owner", "tree", "receipt"):
        check(len({s[key] for s in services}) == len(services) == 6, "duplicate service")
    for key in ("protocol", "inputs", "argv", "base_env", "warm_apc", "apc_hit_tokens", "main"):
        check(all(s[key] == services[0][key] for s in services), "A/B mismatch " + key)

    gains, exact = [], 0
    latency = {name: [] for name in LATENCIES}
    for i, ((a, b), record, free) in enumerate(zip(row["pairs"], row["rounds"], row["free_schedule"]), 1):
        for arm, s in (("A", a), ("B", b)):
            check(s["arm"] == arm and s["round"] == record["round"] == i and s["profile"] == k and
                  s["eligible"] and not s["diagnostic"] and s["peak_http"] == 32 and
                  s["output_tokens"] == 32 * 512 and s["metrics"] == record[arm] and
                  s["wheel"] == (None if arm == "A" else WHEEL) and
                  ((s["direct_calls"] == 0) if arm == "A" else (s["direct_calls"] > 0)), "arm")
            pressure = s["pressure"]
            check(pressure["preemptions"] == 0 and pressure["apc_queries"] == 32 * k * 1024,
                  "input or preemption")
            # Git's JSON export rendered integer-valued Prometheus floats as integers.
            for field in ("apc_hits", "apc_queries", "preemptions", "running_peak_sampled", "waiting_peak_sampled"):
                pressure[field] = float(pressure[field])
            m = s["metrics"]
            check(type(m["wall_ns"]) is int and m["wall_ns"] > 0 and
                  isclose(m["output_tok_s"], 16384e9 / m["wall_ns"], rel_tol=1e-12), "wall time")
        ma, mb = a["metrics"], b["metrics"]
        gains.append(Fraction(ma["wall_ns"], mb["wall_ns"]) - 1)
        for name in LATENCIES:
            latency[name].append(100 * (1 - mb[name] / ma[name]))
        matched = free["measured_exact"]
        check(matched == 32 - len(free["first_differences"]) ==
              owner["checks"]["exact"][f"A{i}-B{i}"], "free schedule")
        exact += matched
    check(digest(row) == REPORT[k] == owner["checks"]["timing"], "timing digest")
    for source in (owner, formal):
        for filename, pin in ((f"report{k}.json", REPORT[k]), (f"review-{k}.json", REVIEW[k])):
            check([r["hash"] for r in source["receipts"] if Path(r["file"]).name == filename] == [pin],
                  "receipt " + filename)
    check(exact + bound["paired_misses"] == 96 and bound["control_equal"] == 96, "schedule comparison")
    improvements = {name: median(values) for name, values in latency.items()}
    improvements["output_tok_s"] = float(median(gains) * 100)
    for name, value in improvements.items():
        check(isclose(value, formal["paired_median_pct"][str(k)][name], abs_tol=1e-10), "median")
    return dict(round_gain_pct=[float(g * 100) for g in gains], median_improvement_pct=improvements,
                throughput_pass=median(gains) >= Fraction(1, 10), free_exact_requests=exact,
                measured_requests=96, free_token_lossless=exact == 96, same_schedule_exact=bound["control_equal"],
                report_sha256=REPORT[k], review_receipt_sha256=REVIEW[k])


def audit(root=ROOT):
    check(sha256((root / PACKAGE).read_bytes()).hexdigest() == WHEEL, "wheel digest")
    prior, formal, qa = (read(root, name) for name in (FORMAL32, FORMAL, QA))
    check(formal["parent"] == FORMAL32 and qa["timing_source"] == FORMAL and
          formal["formal_pairs"] == {"32": 3, "64": 3}, "evidence lineage")
    for key in ("model", "baseline", "hardware"):
        check(prior[key] == formal[key] == qa[key], "deployment")
    quality = qa["quality"]
    check(quality["wheel"] == WHEEL and set(quality["profiles"]) == {"32", "64"}, "QA coverage")
    result = {}
    for k, source in ((32, prior), (64, formal)):
        key = str(k)
        stats = timing(k, source, formal, qa["bound"][key])
        free = quality["profiles"][key]["free"]
        check(set(free) == set(COUNTS), "task set")
        # Restore the original floating representation of zero for the pinned summary.
        for item in free.values():
            for field in ("loss_pp", "relative_loss_pct"):
                item[field] = float(item[field])
        scores = {name: task(free[name], n) for name, n in COUNTS.items()}
        result[key] = dict(stats, tasks=scores,
                           no_item_regression=all(s["no_item_regression"] for s in scores.values()),
                           delivery_pass=stats["throughput_pass"] and all(
                               s["below_one_percent"] for s in scores.values()))
    check(digest(quality) == qa["summary_sha256"] == SUMMARY, "quality digest")
    return dict(version="0.2.0", wheel_sha256=WHEEL, summary_sha256=SUMMARY, profiles=result,
                delivery_pass=all(s["delivery_pass"] for s in result.values()),
                free_token_lossless=all(s["free_token_lossless"] for s in result.values()),
                no_item_regression=all(s["no_item_regression"] for s in result.values()),
                scope="Archived paired throughput >=10% and per-task relative loss <1%. "
                      "MMLU frozen first-line scoring extracts about 9.2% of answers. "
                      "No new runs, no rescore, no claim of lossless inference.")


if __name__ == "__main__":
    report = audit()
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if report["delivery_pass"] else 1)

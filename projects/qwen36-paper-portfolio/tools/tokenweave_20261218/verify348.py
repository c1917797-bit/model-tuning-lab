"""Offline arithmetic verification of the released 0.2.0 bundle (Python 3.9+).

Run from the extracted bundle: python tools/verify348.py
The input is aggregate evidence. No model is loaded and no test is rerun.
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median

WHEEL = "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"
REGRADE = "10eabe78bf560463befa364d453ea120ce1d5b9a368d088edf33d9044f01193c"
MEASUREMENTS = "7de9ba271d9397b1ef1db23847a7c1090e86f0cec6e705b0aefd27767eba2d06"
SUMMARY = "a017636085e95e41374dba26e85320b20bd96d54a07e20482e31db5542580238"
LATENCIES = ("ttft_ms", "tpot_ms", "e2e_ms")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def pin(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sensitivity(table):
    # T correct, F incorrect, U unknown. '=' ties the grades, '!' permits
    # them to vary. Only changed responses can cause additional losses.
    # Empty cells need not occur in a sparse matrix. A missing transition
    # is zero, while a missing observation must still fail coverage.
    c = Counter(table["cells"])
    allowed = {"="+i+i for i in "TFU"} | {"!"+i+j for i in "TFU" for j in "TFU"}
    require(set(c) <= allowed and all(type(n) is int and n >= 0 for n in c.values()), "cell")
    require(sum(c.values()) == table["count"] == 14042, "MMLU coverage")
    a,b = [sum(count for s,count in c.items() if s[i] == "T") for i in (1,2)]
    require([a,b] == table["confirmed_correct"], "MMLU options")
    possible_lost = sum(c["!"+i+j] for i in "TU" for j in "FU")
    reference = a+c["!UU"]+c["!UF"]
    high = reference+c["!UT"]
    net_denominator = high + (c["=UU"] if b > high else 0)
    ans = {}
    for key,n,d in [("worst_gross",possible_lost,reference), ("worst_net",high-b,net_denominator)]:
        row = table[key]
        require(d > 0 and n == row["numerator"] and d == row["denominator"] and
                row["below_one_percent"] == (100*n < d) and isclose(row["pct"],100*n/d), key)
        ans[key+"_pct"] = 100*n/d
    return ans


def profile(row, pairs):
    require(len(pairs) == 3 and row["measured_requests"] == 96, "three BS32 pairs")
    gains = []
    latencies = {k: [] for k in LATENCIES}
    rounds = []
    for (a,b), recorded in zip(pairs,row["round_gain_pct"]):
        x,y = a["wall_ns"], b["wall_ns"]
        gain = Fraction(x,y)-1
        require(x > 0 and y > 0 and isclose(float(gain*100),recorded), "throughput")
        gains.append(gain)
        for k in LATENCIES:
            latencies[k].append(100*(1-b[k]/a[k]))
        rounds.append(dict(A_tok_s=16384e9/x,B_tok_s=16384e9/y,gain_pct=float(gain*100)))
    require(len(gains) == len(row["round_gain_pct"]) == 3, "rounds")
    changes = {k:median(v) for k,v in latencies.items()}
    changes["output_tok_s"] = float(median(gains)*100)
    require(all(isclose(row["median_improvement_pct"][k],v) for k,v in changes.items()), "median")
    meets = median(gains) >= Fraction(1,10)
    tasks = {}
    for name,n in (("GSM8K",1319), ("HumanEval",164), ("MMLU",14042)):
        task = row["tasks"][name]
        a,b = task["baseline"],task["candidate"]
        lost = len(task["lost"])
        require(task["count"] == n and 0 < a <= n and 0 <= b <= n and
                a-lost+task["gained"] == b and isclose(task["relative_loss_pct"],100*(a-b)/a)
                and task["below_one_percent"] == (100*(a-b)<a), name)
        tasks[name] = dict(A=a,B=b,N=n,loss_pct=100*(a-b)/a,lost=lost)
        meets = meets and 100*(a-b) < a
    require(row["delivery_pass"] == meets, "decision")
    return dict(rounds=rounds,improvement_pct=changes,tasks=tasks,delivery_pass=meets,
                free_exact=row["free_exact_requests"],free_total=row["measured_requests"])


def verify(wheel, details, report):
    require(pin(details) == MEASUREMENTS and pin(report) == SUMMARY, "aggregate evidence changed")
    require(sha256(wheel).hexdigest() == WHEEL == report["wheel_sha256"] == details["wheel_sha256"],
            "wheel checksum")

    require(details["arm_order"] == ["A","B"] and details["output_tokens"] == 32*512, "protocol")
    rows = {}
    for k in ("32","64"):
        rows[k] = profile(report["profiles"][k],details["rounds"][k])
        rows[k]["diagnostic_only"] = sensitivity(details["mmlu_sensitivity"]["profiles"][k])
    return dict(profiles=rows,delivery_pass=all(v["delivery_pass"] for v in rows.values()),
                free_token_lossless=report["free_token_lossless"],frozen_MMLU_first_line_coverage="~9.2%",
                scope="Archived aggregates only. Sensitivity checks do not replace the frozen score.")


def regrade_counts(summary, report):
    """Reconcile the transition matrices with the frozen scoring report."""
    require(pin(summary) == REGRADE, "regrade digest")
    require(summary["wheel"] == report["wheel_sha256"] == WHEEL and
            summary["subjects"] == 57 and summary["responses"] == 4 * 14042 and
            summary["diagnostic_only"] and not summary["original_scoring_changed"], "source")
    out = {}
    for k in ("32", "64"):
        row = summary["profiles"][k]
        original = report["profiles"][k]["tasks"]["MMLU"]
        n = row["pairs"]
        require(n == original["count"] == 14042 and
                sorted(map(int, row["frozen_losses_by_terminal_formatted_literal"])) ==
                sorted(original["lost"]), "coverage")
        results = {}
        status = {"correct", "wrong", "unknown"}
        for rule in ("frozen", "terminal", "formatted", "literal"):
            table = row["scores"][rule]
            cells = table["transitions"]
            require(set(cells) <= {x+"_"+y for x in status for y in status} and
                    all(type(v) is int and v >= 0 for v in cells.values()) and
                    sum(cells.values()) == n, "transitions")
            def totals(name):
                return [sum(v for key,v in cells.items() if key.split("_")[i] == name)
                        for i in (0,1)]
            a, b = totals("correct")
            unknown = totals("unknown")
            require(a > 0 and table["correct"] == [a,b] and table["unknown"] == unknown and
                    isclose(table["relative_loss_pct"], 100*(a-b)/a), rule)
            lost = cells.get("correct_unknown", 0) + cells.get("correct_wrong", 0)
            if rule == "frozen":
                require([a,b] == [original["baseline"],original["candidate"]] and
                        lost == len(original["lost"]), "frozen")
            if rule == "literal":
                transitions = row["literal_transitions"]
                loss_ids = [i for key, ids in transitions.items() if key.startswith("correct_to_")
                            for i in ids]
                require(len(set(loss_ids)) == len(loss_ids) == lost and
                        len(transitions["correct_to_wrong"]) == cells["correct_wrong"] and
                        all(sum(c.values()) == n for c in row["stops"]), "loss split")
            results[rule] = dict(correct=[a,b], parsed=[n-v for v in unknown], lost=lost,
                                 explicit_wrong=cells.get("correct_wrong", 0), loss_pct=100*(a-b)/a)
        out[k] = dict(rules=results, conflict_withheld=sensitivity(row["conflict_withheld"]))
    return out


def run(root):
    wheel = (root/"plugin/wheels/q38_weave-0.2.0-py3-none-any.whl").read_bytes()
    def read(name):
        return json.loads((root/"reports"/name).read_bytes())
    report = read("threshold337.json")
    result = verify(wheel, read("Q38_WEAVE_020_COUNTS.json"), report)
    result["mmlu_recheck"] = regrade_counts(read("Q38_WEAVE_020_REGRADE.json"), report)
    return result


if __name__ == "__main__":
    try:
        result = run(Path(__file__).resolve().parents[1])
    except (OSError,ValueError) as exc:
        raise SystemExit(f"Verification failed: {exc}") from exc
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if result["delivery_pass"] else 1)

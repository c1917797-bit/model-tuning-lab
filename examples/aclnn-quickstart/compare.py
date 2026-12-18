"""Report paired synchronous trials. Refuse incomplete or contaminated samples."""
import argparse
import csv
import math
from statistics import mean, quantiles


def read_blocks(lines, cases, rounds, samples):
    if (not cases or len(set(cases)) != len(cases) or rounds < 2
            or rounds % 2 or samples < 2 or not all(cases)):
        raise ValueError("use distinct case IDs, even rounds >= 2 and samples >= 2")
    rows = iter(csv.reader(lines))
    blocks = {}
    for case in cases:
        for r in range(rounds):
            for mode in ("AB" if r % 2 == 0 else "BA"):
                values = []
                for i in range(samples):
                    row = next(rows, [])
                    if len(row) != 5 or row[:4] != [case, str(r), mode, str(i)]:
                        raise ValueError(f"expected {case},{r},{mode},{i},us")
                    us = float(row[4])
                    if not math.isfinite(us) or us <= 0:
                        raise ValueError(f"invalid duration {row[4]}")
                    values.append(us)
                blocks[case, r, mode] = values
    if next(rows, None) is not None:
        raise ValueError("unexpected extra samples")
    return blocks


def p95(values):
    return quantiles(values, n=100, method="inclusive")[94]


def summarize(pairs):
    """Equal sample counts per block. Ratios compare means, never average ratios."""
    if not pairs or len({len(v) for pair in pairs for v in pair}) != 1:
        raise ValueError("unbalanced comparison")
    a, b = ([x for pair in pairs for x in pair[k]] for k in (0, 1))
    return dict(a_us=mean(a), b_us=mean(b), drop_pct=100 * (1 - mean(b) / mean(a)),
                a_p95=p95(a), b_p95=p95(b),
                mean_wins=sum(mean(y) < mean(x) for x, y in pairs),
                p95_wins=sum(p95(y) < p95(x) for x, y in pairs), pairs=len(pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--cases", required=True, help="IDs in invocation order, comma separated")
    parser.add_argument("--rounds", default=4, type=int)
    parser.add_argument("--samples", default=100, type=int)
    args = parser.parse_args()
    cases = args.cases.split(",")
    with open(args.csv, encoding="utf-8", newline="") as src:
        data = read_blocks(src, cases, args.rounds, args.samples)
    print("case  A_us  B_us  drop_pct  A_p95  B_p95  mean_wins  p95_wins")
    for case in cases:
        result = summarize([(data[case, r, "A"], data[case, r, "B"])
                            for r in range(args.rounds)])
        print(case, "{a_us:.3f} {b_us:.3f} {drop_pct:+.2f} {a_p95:.3f} {b_p95:.3f}"
                    " {mean_wins}/{pairs} {p95_wins}/{pairs}".format(**result))
    print("Screen only. Confirm in fresh processes under the target workload.")


if __name__ == "__main__":
    main()

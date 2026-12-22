"""S73 conditional budgets on audited joint70 / cycle71_read samples.

critical33.restore_path stops at the third Q GEMM on each transition.
It retains merge_q, attention and GDN. In particular, merge_q is the
four-layer main-stream Q restoration, not the Q GEMM or merge_norm.
Nested FIA/FLA costs are removed from the outer bodies before any trial.
No evidence of achievable speed, accuracy or changes to the execution DAG.
"""
from math import isclose, isfinite
from statistics import mean

import joint70 as j

CASES = {"current": (0., 0.), "183.7+0": (183.7, 0.),
         "200+20": (200., .20), "220+30": (220., .30)}
OPTIONS = {"merge_q": (0,), "gdn_minus_fla": (1,), "attention_minus_fia": (2,),
           "merge_q_gdn": (0, 1), "all": (0, 1, 2)}


def parts(e, m):
    # Reject double counting or mismatched clocks. The pinned summarizer
    # clips small inverted merge intervals to zero under the same tolerance.
    for k in ("whole", "merge_q", "gdn", "attention", "fla", "fia"):
        j.check(type(m[k]) in (int, float) and isfinite(m[k]) and m[k] >= 0,
                "invalid clock "+k)
    restores = 0.
    for i in range(2, 6):
        a, b = (e[f"{i}/merge_q.{side}"] for side in ("start", "end"))
        j.check(e[f"{i}/q.2.end"] <= a+.002 and a <= b+.002 and
                b <= e[f"{i}/end"]+.002, "Q restore order")
        restores += max(0., b-a)
    j.check(abs(restores-m["merge_q"]) <= j.TOL and abs(m["whole"]-e["done"]) <= j.TOL,
            "Q restore or cycle drift")
    j.check(0 < m["fla"] <= m["gdn"] and 0 < m["fia"] <= m["attention"],
            "invalid nested clocks")
    return (m["merge_q"], m["gdn"]-m["fla"], m["attention"]-m["fia"],
            m["fia"], m["fla"])


def pct(fn, target):
    if gap(target, fn(0.)) == 0.:
        return 0.
    if isclose(fn(1.), target, rel_tol=1e-13, abs_tol=0.):
        return 100.
    value = j.minimum(fn, target, 1.)
    return None if value is None else value*100


def gap(target, saved):
    # Whole-cycle subtraction can lose a few last bits at exact equality.
    return 0. if isclose(target, saved, rel_tol=1e-13, abs_tol=0.) else max(0., target-saved)


def option(frames, terms, target, base):
    # Zero-cost removals use only disjoint measured windows of *one* rank.
    # After each trial (including bisection), choose a new slow rank.
    data = [(whole, [(left, sum(p[i] for i in terms), p[3]+p[4])
                     for left, p in ranks]) for whole, ranks in frames]

    def gain(fraction, core=0.):
        return mean(whole-max(left-fraction*extra-core*kernels
                              for left, extra, kernels in ranks)
                    for whole, ranks in data)

    ceiling = gain(1.)
    j.check(ceiling+j.TOL >= base and abs(gain(0.)-base) <= j.TOL, "residual budget")
    return dict(ceiling_ms=ceiling, increment_ms=max(0., ceiling-base),
                required_pct=pct(gain, target), remaining_ms=gap(target, ceiling),
                required_fia_fla_pct=pct(lambda f: gain(1., f), target),
                ceiling_with_fia_fla_ms=gain(1., 1.))


def screen(samples, target_ms):
    """Mean over matched cycles, in milliseconds. Use one tier per invocation."""
    samples = list(samples)
    j.check(samples and type(target_ms) in (float, int) and isfinite(target_ms)
            and target_ms > 0, "missing samples or target")
    raw = []
    for s in samples:
        ranks = s["ranks"]
        j.check(len(ranks) == 4 and type(s["slow"]) is int and
                s["slow"] == max(range(4), key=lambda r: ranks[r][1]["whole"]),
                "four ranks or slow rank drift")
        if "n" in s:
            j.check(s["tasks"] == j.work(s["n"]), "logical work drift")
        raw.append([parts(e, m) for e, m in ranks])
    cases = {}
    for key, (rate, comm) in CASES.items():
        projection = j.project(samples, rate, comm)
        frames = []
        for (whole, ranks), p in zip(projection, raw):
            j.check(len(ranks) == 4 and all(sum(v) <= left+j.TOL and
                    abs(v[3]+v[4]-core["fia_fla"]) <= j.TOL
                    for (left, core), v in zip(ranks, p)), "overlapping budgets")
            frames.append((whole, [(rank[0], v) for rank, v in zip(ranks, p)]))
        base = j.estimate(projection)
        j.check(key != "current" or abs(base) <= j.TOL, "baseline shifted")
        cases[key] = dict(rate_tflops=rate, sum_norm_reduction_pct=100*comm,
                          projected_saving_ms=base, need_more_ms=gap(target_ms, base),
                          options={name: option(frames, indices, target_ms, base)
                                   for name, indices in OPTIONS.items()})
    return dict(samples=len(samples), target_ms=target_ms,
                measured_whole_ms=mean(s["ranks"][s["slow"]][1]["whole"] for s in samples),
                cases=cases, conditional_only=True, throughput_claim=False,
                notes=["Each ceiling includes the case projection and SUM+norm savings.",
                       "Options overlap. Never add their ceilings.",
                       "required_pct uniformly shortens only the listed residual intervals.",
                       "remaining_ms is the net gap after fully removing those intervals.",
                       "required_fia_fla_pct then uniformly shortens measured FIA and FLA.",
                       "Null means unreachable even at 100%. Rates and removals are hypothetical."])

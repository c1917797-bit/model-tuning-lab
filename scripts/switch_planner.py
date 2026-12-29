"""Offline model-switch decisions. Inputs are reviewed candidates, not executable commands."""
import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np


def cover(nodes, options, interactions):
    """Binary exact cover. null pair cost forbids incompatible implementations."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    names = list(options)
    n = len(names)
    if not nodes or len(set(nodes)) != len(nodes) or any(
        not v[0] or not set(v[0]) <= set(nodes) for v in options.values()
    ):
        raise ValueError("invalid graph")
    eye = np.eye(n + len(interactions))
    costs = [v[1] for v in options.values()]
    constraints = []
    for node in nodes:
        row = sum((eye[i] for i, key in enumerate(names) if node in options[key][0]),
                  np.zeros(len(eye)))
        constraints.append(LinearConstraint(row, 1, 1))
    for k, (a, b, cost) in enumerate(interactions):
        x, y, z = eye[names.index(a)], eye[names.index(b)], eye[n+k]
        costs.append(cost or 0)
        constraints += [LinearConstraint(z-x, -np.inf, 0), LinearConstraint(z-y, -np.inf, 0),
                        LinearConstraint(x+y-z, -np.inf, 1)]
        if cost is None:
            constraints.append(LinearConstraint(z, 0, 0))
    result = milp(costs, integrality=1, bounds=Bounds(0, 1), constraints=constraints)
    if not result.success:
        raise ValueError("no verified feasible cover")
    return dict(selected=[k for i, k in enumerate(names) if result.x[i] > .5],
                cost=float(result.fun))


EFFICIENCY = "pass_probability_per_card_second"


def _efficiency(success, first_cost, alternatives):
    """Optimize E[pass] / E[cost] for one fixed first trial on the GP draws.

    Dinkelbach iteration. Given the current rate, each failed first draw can
    either stop (column zero) or maximize conditional pass probability minus
    rate times extra cost. A successful first draw always stops.
    """
    success = np.asarray(success, dtype=bool)
    alternatives = sorted(alternatives, key=lambda a: a[0])
    costs = np.array([0.] + [cost for cost, _ in alternatives])
    probabilities = np.column_stack([np.zeros(len(success))] + [p for _, p in alternatives])
    rate = float(success.mean()) / first_cost
    for _ in range(64):
        charge = rate * costs
        net = probabilities - charge
        # A tie does not justify another measurement. Avoid a one-ulp charge
        # discrepancy forcing a continuation at the optimum.
        net[np.isclose(probabilities, charge, rtol=1e-12, atol=0)] = 0
        chosen = np.argmax(net, axis=1)
        chosen[success] = 0
        extra = probabilities[np.arange(len(success)), chosen]
        probability = float(success.mean() + extra.mean())
        expected = first_cost + float(costs[chosen].mean())
        updated = probability / expected
        if not np.isfinite(updated) or not np.isfinite(expected):
            raise ValueError("nonfinite expected cost or efficiency")
        if updated <= rate or np.isclose(updated, rate, rtol=1e-12, atol=0):
            return dict(pass_probability=probability, expected_card_seconds=expected,
                        continuation_probability=float((chosen != 0).mean()),
                        pass_probability_per_card_second=updated)
        rate = updated
    raise ValueError("efficiency policy did not converge")


def search(x, y, candidates, seed=7, draws=128, *, successors=None, card_seconds=None,
           calibration=None):
    """ICM on signed SLA margins. successors[i][j] permits j after trying i.

    With no feasible second trial the two-step value reduces to the one-step
    probability. The default retains every distinct pair and the original draws.
    Providing card_seconds additionally ranks feasible policies by pass rate
    per expected card-second. The caller must supply the hard successor mask.
    """
    x, y, q = map(lambda a: np.asarray(a, float), (x, y, candidates))
    if len(x) != len(y) or len(x) < 2 or not len(q) or y.ndim != 2:
        raise ValueError("need paired observations and at least one candidate")
    if successors is not None:
        successors = np.asarray(successors)
        if (successors.shape != (len(q), len(q)) or successors.dtype != np.bool_
                or np.diag(successors).any()):
            raise ValueError("expected a boolean successor matrix without self-trials")
    if card_seconds is not None:
        if (successors is None or len(card_seconds) != len(q)
                or not all(type(c) in (float, int) and np.isfinite(c) and c > 0
                           for c in card_seconds)):
            raise ValueError("need a feasibility mask and positive card-seconds per candidate")
    m = y.shape[1]
    tasks = np.atleast_2d(np.cov(y.T)) + .05*np.eye(m)
    def kernel(a, b):
        d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
        return np.kron(np.exp(-d2 / 2), tasks)
    cross = kernel(q, x)
    weights = np.linalg.solve(kernel(x, x)+.01*np.eye(y.size), cross.T).T
    mean = weights @ y.ravel()
    cov = kernel(q, q) + .01*np.eye(len(mean)) - weights @ cross.T
    args = (m, seed, draws, successors, card_seconds)
    if calibration is None:
        return _acquire(mean, cov, *args)
    # Couple the raw and corrected forecasts with identical random draws.
    raw = _acquire(mean, cov, *args, details=True)
    scores = raw
    if calibration["active"]:
        bias, scale = (np.asarray(calibration[k], float) for k in ("bias_z", "scale"))
        if (m != 3 or bias.shape != (m,) or scale.shape != (m,)
                or not np.isfinite([bias, scale]).all() or (scale < 1).any()):
            raise ValueError("invalid calibration moments")
        # A diagonal congruence transforms the whole joint covariance, including
        # the off-diagonal blocks used to condition simulated second trials.
        factors = np.tile(scale, len(q))
        mean = mean + np.sqrt(np.diag(cov)) * np.tile(bias, len(q))
        cov = cov * np.outer(factors, factors)
        scores = _acquire(mean, cov, *args, details=True)
    lookup = {s["index"]: s for s in raw}
    return [dict(s, raw_gp=lookup[s["index"]]) for s in scores]


def _acquire(mean, cov, m, seed, draws, successors, card_seconds, *, details=False):
    rng = np.random.default_rng(seed)
    count = len(mean) // m
    scores = []
    for i in range(count):
        idx = np.arange(i*m, (i+1)*m)
        block = cov[np.ix_(idx, idx)]
        delta = rng.standard_normal((draws, m)) @ np.linalg.cholesky(block).T
        success = (mean[idx]+delta >= 0).all(axis=1)
        value = success.astype(float)
        alternatives = []
        for j in range(count):
            if j == i:
                continue
            # Keep all one-step samples identical when only the budget changes.
            draws_j = rng.standard_normal((128, m))
            if successors is not None and not successors[i, j]:
                continue
            other = np.arange(j*m, (j+1)*m)
            link = cov[np.ix_(idx, other)]
            beta = np.linalg.solve(block, link)
            residual = cov[np.ix_(other, other)] - link.T @ beta
            noise = draws_j @ np.linalg.cholesky(residual).T
            conditional = mean[other] + delta @ beta
            p = (conditional[:, None, :] + noise >= 0).all(axis=2).mean(axis=1)
            value = np.maximum(value, p)
            if card_seconds is not None:
                alternatives.append((card_seconds[j], p))
        score = dict(index=i, margins=mean[idx].tolist(), one=float(success.mean()),
                     two=float(value.mean()))
        if details:
            sd = np.sqrt(np.diag(block))
            score.update(sd=sd.tolist(), task_pass_probability=[
                NormalDist().cdf(float(z)) for z in mean[idx] / sd
            ])
        if card_seconds is not None:
            score.update(_efficiency(success, card_seconds[i], alternatives))
        scores.append(score)
    if card_seconds is not None:
        return sorted(scores, key=lambda s: s[EFFICIENCY], reverse=True)
    return sorted(scores, key=lambda s: (s["two"], s["one"]), reverse=True)


def transfer(history, target, probes, noise, cost):
    """Bayesian linear regression. Rows are [features, benefit]; include intercept explicitly."""
    t = np.asarray(target, float)
    if noise <= 0 or cost < 0:
        raise ValueError("invalid uncertainty or cost")
    precision = np.eye(len(t))
    rhs = np.zeros(len(t))
    def update(features, gain):
        f = np.asarray(features, float)
        if f.shape != t.shape:
            raise ValueError("inconsistent features")
        precision[:] += np.outer(f, f)/noise**2
        rhs[:] += f*gain/noise**2
    for f, gain in history:
        update(f, gain)
    prior = float(t @ np.linalg.solve(precision, rhs))
    for gain in probes:
        update(t, gain)
    mu = float(t @ np.linalg.solve(precision, rhs))
    sd = float(np.sqrt(t @ np.linalg.solve(precision, t)))
    return dict(prior=prior, posterior=mu, sd=sd, net_lower=mu-1.96*sd-cost,
                route="canary" if len(probes) and mu-1.96*sd > cost else "review")


def plan(case):
    if "calibration" in case["gp"]:
        raise ValueError("calibration requires a verified joint prefix")
    root = Path(__file__).resolve().parents[1]
    skills = ["ascend-architecture-fit", "ascend-source-map", "ascend-operator-optimization",
              "ascend-canary-implementation", "ascend-performance-optimization",
              "ascend-inference-tuning-loop", "ascend-benchmark-evidence",
              "ascend-model-quality-evaluation", "mst-experience-ingestion", "mst-skill-governor"]
    for skill in skills:
        if not (root/".agents"/"skills"/skill/"SKILL.md").is_file():
            raise ValueError(skill)
    migration = transfer(**case["transfer"])
    if any(r["status"] != "accepted" or min(r["margins"]) < 0
           for r in case.get("observations", [])):
        migration["route"] = "review"
    return dict(scope=case["scope"], adaptation=cover(**case["graph"]),
                experiments=search(**case["gp"]), migration=migration,
                skills=skills, execution="offline_only", deployment_permitted=False)


if __name__ == "__main__":
    print(json.dumps(plan(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))),
                     ensure_ascii=False, indent=2, allow_nan=False))

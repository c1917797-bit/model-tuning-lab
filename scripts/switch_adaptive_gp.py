"""Opt-in joint scoring with adaptive Gaussian orthant integration.

Keep the historical planner and its pinned price books intact. Use its ICM
kernel, observation noise, stratified policy paths and conditional rescaling.
The fixed-event probabilities here do not depend on path hit counts.
"""

from functools import lru_cache
import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr, ndtri, roots_legendre
from scipy.stats import qmc

from switch_planner import EFFICIENCY, _innovations, _match_union


@lru_cache(maxsize=12)
def _grid(dim, order):
    """Cluster points near the two inverse-normal singularities."""
    x, w = roots_legendre(order)
    t = (1 + x) / 2
    u, weight = t * t * (3 - 2 * t), 3 * t * (1 - t) * w
    if dim == 1:
        return u[None, :], weight
    return np.array([np.repeat(u, order), np.tile(u, order)]), np.kron(weight, weight)


@lru_cache(maxsize=6)
def _design(dim, seed):
    # Two independent scrambles, always consumed in nested prefixes.
    return qmc.Sobol(dim, scramble=True, seed=seed).random_base2(13).T.copy()


def _integrand(mu, lower, points):
    """Genz separation of variables for P(mu + LZ >= 0)."""
    mass = 1.0
    latent = []
    for i, offset in enumerate(mu):
        center = offset + sum(lower[i, j] * z for j, z in enumerate(latent))
        p = ndtr(center / lower[i, i])
        mass = mass * p
        if i < len(points):
            # Invert the survival probability directly. Avoid 1 - tiny.
            latent.append(-ndtri(np.maximum(p * points[i], np.finfo(float).tiny)))
    return mass


def _integrate(mu, cov):
    """Integrate one connected component. Refinement is local to this event."""
    if len(mu) == 1:
        return float(ndtr(mu[0] / math.sqrt(cov[0, 0])))
    # Start with the hardest constraint to reduce variance in the tails.
    order = np.argsort(mu / np.sqrt(cov.diagonal()), kind="stable")
    mu = mu[order]
    lower = np.linalg.cholesky(cov[np.ix_(order, order)])
    dim = len(mu) - 1
    if dim <= 2:
        previous = None
        for n in (12, 24, 48, 96):
            nodes, weights = _grid(dim, n)
            value = float(np.sum(weights * _integrand(mu, lower, nodes)))
            if previous is not None and math.isclose(value, previous, rel_tol=1e-7, abs_tol=1e-12):
                break
            previous = value
    else:
        designs = [_design(dim, seed) for seed in (17, 43)]
        totals = np.zeros(2)
        start = 0
        for end in (128, 512, 2048, 8192):
            for i, design in enumerate(designs):
                totals[i] += _integrand(mu, lower, design[:, start:end]).sum()
            value = float(totals.mean() / end)
            # A convergence diagnostic, not a certified error bound.
            tol = min(1e-5, 5e-4 * value)
            if start and max(abs(previous - value), abs(totals[0] - totals[1]) / end) <= tol:
                break
            start, previous = end, value
    if not math.isfinite(value):
        raise ValueError("nonfinite Gaussian integral")
    return min(1.0, value)


def _orthant(mu, cov):
    """Factor exactly independent tasks before numerical integration."""
    pending = set(range(len(mu)))
    result = 1.0
    while pending:
        stack = [min(pending)]
        group = []
        while stack:
            i = stack.pop()
            if i in pending:
                pending.remove(i)
                group.append(i)
                stack.extend(j for j in pending if cov[i, j] != 0)
        group.sort()
        result *= _integrate(mu[group], cov[np.ix_(group, group)])
    return result


def _posterior(x, y, q):
    """Condition the same ICM as switch_planner, with fixed-size per-point solves."""
    m = y.shape[1]
    task = np.atleast_2d(np.cov(y.T)) + 0.05 * np.eye(m)

    def kernel(a, b):
        d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
        return np.kron(np.exp(-d2 / 2), task)

    factor = np.linalg.cholesky(kernel(x, x) + 0.01 * np.eye(y.size))
    target = solve_triangular(factor, y.ravel(), lower=True)
    # Adding an unreachable candidate must not change another marginal by
    # switching the BLAS reduction order of a wider matrix product.
    terms = [solve_triangular(factor, kernel(x, row[None, :]), lower=True) for row in q]
    mu = np.array([w.T @ target for w in terms])
    cov = kernel(q, q) + 0.01 * np.eye(mu.size)
    for i, left in enumerate(terms):
        for j in range(i + 1):
            a, b = slice(i * m, i * m + m), slice(j * m, j * m + m)
            cov[a, b] -= left.T @ terms[j]
            cov[b, a] = cov[a, b].T
    return mu, cov


def _rate(one, two, screen, terminal, alternatives):
    """Dinkelbach policy on conditional misses, weighted by integrated miss mass."""
    upfront = screen + one * terminal
    rate = one / upfront
    # Prefer stopping on ties, then the cheaper screen. Sorting before entry
    # also stabilizes equal-cost ties under candidate permuting.
    options = sorted(alternatives, key=lambda a: a[0])
    count = len(options[0][1]) if options else 1
    p = np.column_stack([np.zeros(count)] + [a[1] for a in options])
    cost = np.array([0] + [a[0] for a in options]) + p * [0, *(a[2] for a in options)]
    for _ in range(64):
        charge = rate * cost
        gain = p - charge
        gain[np.isclose(p, charge, rtol=1e-12, atol=0)] = 0
        choice = np.argmax(gain, axis=1)
        idx = np.arange(count), choice
        # A stopping policy cannot improve on unconstrained continuation.
        # Match the exact single-edge bound even after round-off on the mean.
        passed = min(two, one + (1 - one) * float(p[idx].mean()))
        expected = upfront + (1 - one) * float(cost[idx].mean())
        updated = passed / expected
        if not math.isfinite(updated) or not math.isfinite(expected):
            raise ValueError("nonfinite expected cost or efficiency")
        if updated <= rate or math.isclose(updated, rate, rel_tol=1e-12):
            return dict(
                pass_probability=passed,
                expected_card_seconds=expected,
                continuation_probability=(1 - one) * float((choice != 0).mean()),
                pass_probability_per_card_second=updated,
            )
        rate = updated
    raise ValueError("efficiency policy did not converge")


def _acquire(mu, cov, q, first, second, mask, prices, terminal, details):
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("nonfinite posterior")
    count, m = mu.shape
    blocks = [np.arange(i * m, i * m + m) for i in range(count)]
    marginal = [cov[np.ix_(idx, idx)] for idx in blocks]
    one = [_orthant(center, block) for center, block in zip(mu, marginal)]
    # Canonical ordering for equal standardized margins in correlated pairs.
    order = sorted(range(count), key=lambda i: tuple(q[i]))
    unions = {}
    scores = []
    for i, block in enumerate(marginal):
        deltas = first @ np.linalg.cholesky(block).T
        misses = deltas[(mu[i] + deltas < 0).any(axis=1)]
        values = np.zeros(max(1, len(misses)))
        alternatives = []
        fixed = []
        needs_paths = prices is not None or mask[i].sum() > 1
        for j in order:
            if not mask[i, j]:
                continue
            key = min(i, j), max(i, j)
            if key not in unions:
                a, b = sorted(key, key=lambda k: tuple(q[k]))
                pair = np.concatenate((blocks[a], blocks[b]))
                both = _orthant(mu[[a, b]].ravel(), cov[np.ix_(pair, pair)])
                unions[key] = min(1.0, max(one[i], one[j], one[i] + one[j] - both))
            union = unions[key]
            fixed.append(union)
            if not needs_paths:
                continue
            target = (union - one[i]) / (1 - one[i]) if one[i] < 1 else 0.0
            if len(misses) and 0 < target < 1:
                link = cov[np.ix_(blocks[i], blocks[j])]
                beta = np.linalg.solve(block, link)
                residual = marginal[j] - link.T @ beta
                noise = second @ np.linalg.cholesky(residual).T
                center = mu[j] + misses @ beta
                conditional = (center[:, None, :] + noise >= 0).all(axis=2).mean(axis=1)
                p = _match_union(conditional, 0.0, float(conditional.mean()), target)
            else:
                # A nonzero miss probability can survive an all-success design.
                # Use the conditional mean, without claiming adaptive benefit.
                p = np.full_like(values, target)
            values = np.maximum(values, p)
            if prices is not None:
                alternatives.append((prices[j], p, terminal[j]))
        two = one[i]
        if len(fixed) == 1:
            two = fixed[0]
        elif fixed:
            ceiling = one[i] + math.fsum(u - one[i] for u in fixed)
            estimate = one[i] + (1 - one[i]) * float(values.mean())
            two = max(max(fixed), min(1.0, ceiling, estimate))
        score = dict(index=i, margins=mu[i].tolist(), one=one[i], two=two)
        if details:
            sd = np.sqrt(block.diagonal())
            score.update(sd=sd.tolist(), task_pass_probability=ndtr(mu[i] / sd).tolist())
        if prices is not None:
            score.update(_rate(one[i], two, prices[i], terminal[i], alternatives))
        scores.append(score)
    if prices is not None:
        return sorted(scores, key=lambda s: s[EFFICIENCY], reverse=True)
    return sorted(scores, key=lambda s: (s["two"], s["one"]), reverse=True)


def search(
    x,
    y,
    candidates,
    seed=7,
    draws=128,
    *,
    successors=None,
    card_seconds=None,
    calibration=None,
    pass_costs=None,
):
    """Score joint proposals, retaining the legacy hard mask and billing rules."""
    x, y, q = (np.asarray(a, float) for a in (x, y, candidates))
    if (
        any(a.ndim != 2 or not a.size or not np.isfinite(a).all() for a in (x, y, q))
        or len(x) != len(y)
        or len(x) < 2
        or x.shape[1] != q.shape[1]
        or y.shape[1] > 3
        or type(draws) is not int
        or draws < 1
    ):
        raise ValueError("need finite paired data, one to three margins and positive draws")
    n, m = len(q), y.shape[1]
    mask = ~np.eye(n, dtype=bool) if successors is None else np.asarray(successors)
    if mask.shape != (n, n) or mask.dtype != np.bool_ or np.diag(mask).any():
        raise ValueError("expected a boolean successor matrix without self-trials")
    if card_seconds is not None and (
        successors is None
        or len(card_seconds) != n
        or not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in card_seconds)
    ):
        raise ValueError("need a feasibility mask and positive card-seconds per candidate")
    if pass_costs is not None and (
        card_seconds is None
        or len(pass_costs) != n
        or not all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in pass_costs)
    ):
        raise ValueError("need a nonnegative pass cost for every priced screen")
    mu, cov = _posterior(x, y, q)
    rng = np.random.default_rng(seed)
    args = (
        q,
        _innovations(rng, draws, m),
        _innovations(rng, 128, m),
        mask,
        card_seconds,
        [0] * n if pass_costs is None else pass_costs,
        calibration is not None,
    )
    raw = _acquire(mu, cov, *args)
    if calibration is None:
        return raw
    scores = raw
    if calibration["active"]:
        bias, scale = (np.asarray(calibration[k], float) for k in ("bias_z", "scale"))
        if (
            m != 3
            or bias.shape != (m,)
            or scale.shape != (m,)
            or not np.isfinite([bias, scale]).all()
            or (scale < 1).any()
        ):
            raise ValueError("invalid calibration moments")
        factors = np.tile(scale, n)
        with np.errstate(over="ignore", invalid="ignore"):
            corrected = mu + np.sqrt(cov.diagonal()).reshape(n, m) * bias
            scaled = cov * np.outer(factors, factors)
        scores = _acquire(corrected, scaled, *args)
    lookup = {s["index"]: s for s in raw}
    return [dict(s, raw_gp=lookup[s["index"]]) for s in scores]

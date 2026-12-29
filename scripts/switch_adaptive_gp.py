"""Opt-in joint scoring with adaptive Gaussian orthant integration.

Keep the historical planner and its pinned price books intact. Use its ICM
kernel, observation noise and fixed-pair calibration. Integrate over strata
of first failures, then over conditional successor noise.
The fixed-event probabilities here do not depend on path hit counts.
"""

from functools import lru_cache
import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr, ndtri, roots_legendre
from scipy.stats import qmc

from switch_planner import EFFICIENCY, _match_union


@lru_cache(maxsize=12)
def _grid(dim, order):
    """Cluster points near the two inverse-normal singularities."""
    x, w = roots_legendre(order)
    t = (1 + x) / 2
    u, weight = t * t * (3 - 2 * t), 3 * t * (1 - t) * w
    if dim == 1:
        return u[None, :], weight
    return np.array([np.repeat(u, order), np.tile(u, order)]), np.kron(weight, weight)


@lru_cache(maxsize=12)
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


def _integrate(mu, cov, *, refinement=False):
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
        sizes = (24, 48, 96, 192) if refinement else (12, 24, 48, 96)
        for n in sizes:
            nodes, weights = _grid(dim, n)
            value = float(np.sum(weights * _integrand(mu, lower, nodes)))
            if previous is not None and math.isclose(value, previous, rel_tol=1e-7, abs_tol=1e-12):
                break
            previous = value
    else:
        seeds = (101, 103) if refinement else (17, 43)
        designs = [_design(dim, seed) for seed in seeds]
        totals = np.zeros(2)
        start = 0
        for end in (128, 512, 2048, 8192):
            for i, design in enumerate(designs):
                totals[i] += _integrand(mu, lower, design[:, start:end]).sum()
            value = float(totals.mean() / end)
            # A convergence diagnostic, not a certified error bound.
            tol = min(1e-5, 5e-4 * value)
            if refinement:
                tol /= 4
            if start and max(abs(previous - value), abs(totals[0] - totals[1]) / end) <= tol:
                break
            start, previous = end, value
    if not math.isfinite(value):
        raise ValueError("nonfinite Gaussian integral")
    return min(1.0, value)


def _orthant(mu, cov, *, refinement=False):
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
        result *= _integrate(mu[group], cov[np.ix_(group, group)], refinement=refinement)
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


def _paths(draws, m, seed):
    """Common conditional quantiles, independent of candidates and permitted edges."""
    n = 8 * draws
    # Rank each coordinate within its 1-D strata. Never invert 0 or 1.
    net = qmc.Sobol(m, scramble=True, seed=seed).random_base2((n - 1).bit_length())[:n]
    u = (net.argsort(axis=0).argsort(axis=0).T + 0.5) / n
    # Smooth the two tails of the most restrictive margin. Its quantile is
    # t^3 (10 - 15t + 6t^2), with Jacobian 30 t^2 (1-t)^2.
    t = u[0]
    weight = 30 * (t * (1 - t)) ** 2
    u[0] = t**3 * (10 + t * (6 * t - 15))
    return np.clip(u, np.finfo(float).tiny, np.nextafter(1.0, 0.0)), weight


def _failures(mu, block, paths):
    """Stratify by the first failed constraint in a fixed order.

    Each branch truncates the preceding variables to success and its own
    variable to failure. Later variables are free. The product of conditional
    masses is the importance weight. No rejection of rare failures.
    """
    u, weight = paths
    order = np.argsort(mu / np.sqrt(block.diagonal()), kind="stable")
    lower = np.linalg.cholesky(block[np.ix_(order, order)])
    passed = ndtri(u)
    prefix = weight.copy()
    branches, weights = [], []
    for k, task in enumerate(order):
        center = mu[task] + sum(lower[k, j] * passed[j] for j in range(k))
        z = center / lower[k, k]
        miss = ndtr(-z)
        mass = prefix * miss
        if np.any(mass):
            branch = passed.copy()
            branch[k] = ndtri(np.maximum(u[k] * miss, np.finfo(float).tiny))
            branches.append(branch.T @ lower.T)
            weights.append(mass)
        hit = ndtr(z)
        passed[k] = -ndtri(np.maximum(u[k] * hit, np.finfo(float).tiny))
        prefix = prefix * hit
    if not weights:
        return None, np.ones(1)
    w = np.concatenate(weights)
    return np.concatenate(branches)[:, np.argsort(order)], w / w.sum()


def _conditional_three(rows, lower, nodes, weights):
    """Same Genz recursion as _integrand, with one full tensor per block."""
    tiny = np.finfo(float).tiny
    # Keep Python sum's leading zero and the exact operand order. The first
    # two probabilities visit only one axis of the product grid.
    p0 = ndtr((rows[0] + 0) / lower[0, 0])
    z0 = -ndtri(np.maximum(p0 * nodes[0], tiny))
    p1 = ndtr((rows[1] + (0 + lower[1, 0] * z0)) / lower[1, 1])
    mass = (1.0 * p0) * p1

    # Only z1 and the final probability require both axes. Reuse this
    # private buffer without touching inputs, cached nodes or weights.
    work = np.multiply(p1, nodes[1], order="C")
    np.maximum(work, tiny, out=work)
    ndtri(work, out=work)
    np.negative(work, out=work)
    np.multiply(lower[2, 1], work, out=work)
    np.add(0 + lower[2, 0] * z0, work, out=work)
    np.add(rows[2], work, out=work)
    np.divide(work, lower[2, 2], out=work)
    ndtr(work, out=work)
    np.multiply(mass, work, out=work)
    flat = work.reshape(rows.shape[1], -1)
    np.multiply(flat, weights, out=flat)
    return np.sum(flat, axis=1)


def _conditional(center, residual, *, refinement=False):
    """Integrate the successor noise, avoiding a second hit-or-miss simulation."""
    sd = np.sqrt(residual.diagonal())
    off = residual - np.diag(residual.diagonal())
    if not np.any(off):
        return ndtr(center / sd).prod(axis=1)
    order = np.argsort(center.mean(axis=0) / sd, kind="stable")
    lower = np.linalg.cholesky(residual[np.ix_(order, order)])
    rho = np.max(np.abs(off / np.outer(sd, sd)))
    n = 10 if rho > 0.6 else 5
    if refinement:
        n += 2
    nodes, weights = _grid(len(sd) - 1, n)
    if len(sd) == 3:
        # Keep the two axes separate: the first inverse CDF and the next
        # conditional CDF depend on only n nodes, not all n*n pairs.
        nodes = (nodes[0, ::n, None], nodes[1, None, :n])
    # Bound temporary matrices for explicitly larger path budgets.
    result = np.empty(len(center))
    for start in range(0, len(center), 1024):
        rows = center[start : start + 1024, order].T[:, :, None]
        if len(sd) == 3:
            result[start : start + 1024] = _conditional_three(
                rows[..., None], lower, nodes, weights
            )
        else:
            mass = _integrand(rows, lower, nodes)
            result[start : start + 1024] = np.sum(mass * weights, axis=1)
    return np.clip(result, 0.0, 1.0)


def _widths(p, weights):
    """Local linear interpolation of a weighted conditional probability quantile.

    Intervals meet at most halfway (in probability mass) between neighbors.
    Preserve the mean of every cell. Leave atoms and endpoints unchanged.
    """
    order = np.argsort(p, kind="stable")
    w = weights[order]
    widths = np.zeros_like(p)
    if len(p) > 2:
        distance = w[1:] + w[:-1]
        distance[distance == 0] = 1
        gap = np.diff(p[order])
        # Form a bounded fraction first, even for subnormal tail masses.
        left = gap[:-1] * (w[1:-1] / distance[:-1])
        right = gap[1:] * (w[1:-1] / distance[1:])
        widths[order[1:-1]] = np.minimum(left, right)
    return widths


def _rate(one, two, screen, terminal, alternatives, weights):
    """Dinkelbach policy on conditional misses, weighted by integrated miss mass."""
    upfront = screen + one * terminal
    rate = one / upfront
    # Prefer stopping on ties, then the cheaper screen. Sorting before entry
    # also stabilizes equal-cost ties under candidate permuting.
    options = sorted(alternatives, key=lambda a: a[0])
    count = len(options[0][1]) if options else 1
    p = np.column_stack([np.zeros(count)] + [a[1] for a in options])
    width = np.column_stack([np.zeros(count)] + [_widths(a[1], weights) for a in options])
    fees = np.array([0.0] + [a[0] for a in options])
    validation = np.array([0.0] + [a[2] for a in options])
    for _ in range(64):
        # A finite cell can straddle the stopping boundary. Integrate only
        # its profitable fraction, charging the screen and validation on the
        # corresponding masses. Compare each alternative with stopping.
        slope = 1 - rate * validation
        net = p * slope - rate * fees
        span = width * slope
        part = (net > 0).astype(float)
        crosses = np.abs(net) < span
        part[crosses] = 0.5 * (1 + net[crosses] / span[crosses])
        success = part * (p + width * (1 - part))
        cost = part * fees + success * validation
        charge = rate * cost
        gain = success - charge
        gain[np.isclose(success, charge, rtol=1e-12, atol=0)] = 0
        choice = np.argmax(gain, axis=1)
        idx = np.arange(count), choice
        # A stopping policy cannot improve on unconstrained continuation.
        # Match the exact single-edge bound even after round-off on the mean.
        passed = min(two, one + (1 - one) * float(np.sum(weights * success[idx])))
        expected = upfront + (1 - one) * float(np.sum(weights * cost[idx]))
        updated = passed / expected
        if not math.isfinite(updated) or not math.isfinite(expected):
            raise ValueError("nonfinite expected cost or efficiency")
        if updated <= rate or math.isclose(updated, rate, rel_tol=1e-12):
            return dict(
                pass_probability=passed,
                expected_card_seconds=expected,
                continuation_probability=(1 - one) * min(1.0, float(np.sum(weights * part[idx]))),
                pass_probability_per_card_second=updated,
            )
        rate = updated
    raise ValueError("efficiency policy did not converge")


def _acquire(mu, cov, q, paths, mask, prices, terminal, details, refinement):
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("nonfinite posterior")
    count, m = mu.shape
    blocks = [np.arange(i * m, i * m + m) for i in range(count)]
    marginal = [cov[np.ix_(idx, idx)] for idx in blocks]
    one = [_orthant(center, block, refinement=refinement) for center, block in zip(mu, marginal)]
    # Canonical ordering for equal standardized margins in correlated pairs.
    order = sorted(range(count), key=lambda i: tuple(q[i]))
    unions = {}
    scores = []
    for i, block in enumerate(marginal):
        needs_paths = mask[i].any() and (prices is not None or mask[i].sum() > 1)
        misses, weights = _failures(mu[i], block, paths) if needs_paths else (None, np.ones(1))
        values = np.zeros_like(weights)
        alternatives = []
        fixed = []
        for j in order:
            if not mask[i, j]:
                continue
            key = min(i, j), max(i, j)
            if key not in unions:
                a, b = sorted(key, key=lambda k: tuple(q[k]))
                pair = np.concatenate((blocks[a], blocks[b]))
                both = _orthant(mu[[a, b]].ravel(), cov[np.ix_(pair, pair)], refinement=refinement)
                unions[key] = min(1.0, max(one[i], one[j], one[i] + one[j] - both))
            union = unions[key]
            fixed.append(union)
            if not needs_paths:
                continue
            target = (union - one[i]) / (1 - one[i]) if one[i] < 1 else 0.0
            if misses is not None and 0 < target < 1:
                link = cov[np.ix_(blocks[i], blocks[j])]
                beta = np.linalg.solve(block, link)
                residual = marginal[j] - link.T @ beta
                conditional = _conditional(mu[j] + misses @ beta, residual, refinement=refinement)
                forward = min(1.0, float(np.sum(weights * conditional)))
                p = _match_union(conditional, 0.0, forward, target)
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
            estimate = one[i] + (1 - one[i]) * float(np.sum(weights * values))
            two = max(max(fixed), min(1.0, ceiling, estimate))
        score = dict(index=i, margins=mu[i].tolist(), one=one[i], two=two)
        if details:
            sd = np.sqrt(block.diagonal())
            score.update(sd=sd.tolist(), task_pass_probability=ndtr(mu[i] / sd).tolist())
        if prices is not None:
            score.update(_rate(one[i], two, prices[i], terminal[i], alternatives, weights))
        scores.append(score)
    if prices is not None:
        return sorted(scores, key=lambda s: s[EFFICIENCY], reverse=True)
    return sorted(scores, key=lambda s: (s["two"], s["one"]), reverse=True)


def _condition(mu, cov, observed):
    """Condition a frozen forecast on the verified first outcome, including noise."""
    m = len(observed)
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("nonfinite posterior")
    # Keep one solve per point so adding another legal choice cannot change
    # the rounding order near an efficiency cutoff.
    centers = []
    cross = []
    for i, center in enumerate(mu[1:], 1):
        link = cov[:m, i * m : (i + 1) * m]
        beta = np.linalg.solve(cov[:m, :m], link)
        centers.append(center + (observed - mu[0]) @ beta)
        cross.append(beta)
    return np.array(centers), cov[m:, m:] - cov[m:, :m] @ np.hstack(cross)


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
    condition_last=False,
    refinement=False,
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
    if type(refinement) is not bool:
        raise ValueError("invalid refinement flag")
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
    if type(condition_last) is not bool or (condition_last and (len(x) < 3 or mask.any())):
        raise ValueError("conditioning needs a previous forecast and a final draw")
    if condition_last:
        # Reconstruct the joint distribution *before* observing y[-1].
        # A new sample covariance would change the experiment being priced.
        mu, cov = _posterior(x[:-1], y[:-1], np.vstack([x[-1], q]))
    else:
        mu, cov = _posterior(x, y, q)
    args = (
        q,
        _paths(draws, m, seed) if mask.any() else None,
        mask,
        card_seconds,
        [0] * n if pass_costs is None else pass_costs,
        calibration is not None,
        refinement,
    )

    def score(centers, matrix):
        if condition_last:
            centers, matrix = _condition(centers, matrix, y[-1])
        return _acquire(centers, matrix, *args)

    raw = score(mu, cov)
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
        factors = np.tile(scale, len(mu))
        with np.errstate(over="ignore", invalid="ignore"):
            corrected = mu + np.sqrt(cov.diagonal()).reshape(mu.shape) * bias
            scaled = cov * np.outer(factors, factors)
        scores = score(corrected, scaled)
    lookup = {s["index"]: s for s in raw}
    return [dict(s, raw_gp=lookup[s["index"]]) for s in scores]

"""Offline model-switch decisions. Inputs are reviewed candidates, not executable commands."""
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np


def _cover_weights(costs, names, options, tiers, nodes):
    """Integer price units above four base-(N+1) digits for the scope of changes."""
    scale = math.lcm(*(c.denominator for c in costs))
    prices = [c.numerator * (scale // c.denominator) for c in costs]
    unit = math.gcd(*prices) or 1
    weights = [p // unit for p in prices]
    if tiers is not None:
        if set(tiers) != set(names) or any(
            type(v) is not int or v not in range(5) for v in tiers.values()
        ):
            raise ValueError("invalid intervention tiers")
        base = len(nodes) + 1
        weights = [v * base**4 for v in weights]
        for i, key in enumerate(names):
            if tiers[key]:
                weights[i] += len(options[key][0]) * base ** (tiers[key] - 1)
    return weights


def _cover_small(weights, groups, pairs):
    """Exact branch search when a host lacks SciPy. Never return a partial optimum."""
    count = len(weights) - len(pairs)
    if count > 64 or len(groups) > 64 or len(pairs) > 2048:
        raise ValueError("large exact cover needs scipy.optimize.milp")
    masks = [sum(1 << n for n, g in enumerate(groups) if i in g) for i in range(count)]
    best = None
    visits = 0

    def visit(covered, chosen, subtotal):
        nonlocal best, visits
        visits += 1
        if visits > 100_000:
            raise ValueError("exact cover search limit reached, install scipy.optimize.milp")
        if best is not None and subtotal >= best[0]:
            return
        if covered == (1 << len(groups)) - 1:
            bits = [int(i in chosen) for i in range(count)]
            for left, right, _, forbidden in pairs:
                hit = bits[left] * bits[right]
                if hit and forbidden:
                    return
                bits.append(hit)
            total = sum(v * w for v, w in zip(bits, weights))
            if best is None or total < best[0]:
                best = total, bits
            return
        options = min(
            (
                [i for i in group if not masks[i] & covered]
                for n, group in enumerate(groups)
                if not covered & (1 << n)
            ),
            key=len,
        )
        for i in sorted(options, key=weights.__getitem__):
            visit(covered | masks[i], chosen | {i}, subtotal + weights[i])

    visit(0, set(), 0)
    if best is None:
        raise ValueError("no verified feasible cover")
    return best[1]


def _cover_milp(weights, groups, pairs):
    """Minimize a nonnegative integer score with bounded MILP coefficients."""
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
    except ImportError:
        return _cover_small(weights, groups, pairs)

    # Exactly one candidate in each group is selected. Subtracting these
    # constants avoids paying for high digits common to all feasible covers.
    for group in groups:
        if not group:
            raise ValueError("no verified feasible cover")
        offset = min(weights[i] for i in group)
        for i in group:
            weights[i] -= offset
    width = len(weights)
    bits = 12
    radix = 1 << bits
    shifts = list(range(0, max(1, max(weights).bit_length()), bits))[::-1]
    # At any prefix, dropping the lower digits changes a scaled solution's
    # objective by less than width. Retain the whole possible carry as an
    # integer slack. Fixing the single best prefix would lose valid optima.
    extras = len(shifts) - 1
    eye = np.eye(width + extras)
    bounds = Bounds(0, [1] * width + [width] * extras)
    constraints = [LinearConstraint(eye[group].sum(axis=0), 1, 1) for group in groups]
    for i, j, k, forbidden in pairs:
        x, y, z = eye[i], eye[j], eye[k]
        constraints.extend(
            (
                LinearConstraint(z - x, -np.inf, 0),
                LinearConstraint(z - y, -np.inf, 0),
                LinearConstraint(x + y - z, -np.inf, 1),
            )
        )
        if forbidden:
            constraints.append(LinearConstraint(z, 0, 0))

    prefix = 0
    for stage, shift in enumerate(shifts):
        objective = np.zeros(len(eye))
        objective[:width] = [(w >> shift) % radix for w in weights]
        if stage:
            objective[width + stage - 1] = radix
        result = milp(
            objective,
            integrality=1,
            bounds=bounds,
            constraints=constraints,
            options={"mip_rel_gap": 0.0},
        )
        if not result.success:
            raise ValueError("no verified feasible cover")
        chosen = np.rint(result.x)
        optimum = round(result.fun)
        prefix = prefix * radix + optimum
        # Audit the discrete cover, pair indicators and objective independently.
        if not np.all((bounds.lb <= chosen) & (chosen <= bounds.ub)) or prefix != sum(
            w >> shift for w, bit in zip(weights, chosen) if bit
        ):
            raise ValueError("unverified integer cover")
        for constraint in constraints:
            value = constraint.A @ chosen
            if not np.all((constraint.lb <= value) & (value <= constraint.ub)):
                raise ValueError("unverified cover constraint")
        if shift:
            objective[width + stage] = -1
            constraints.append(LinearConstraint(objective, optimum, optimum))
    return chosen[:width]


def cover(nodes, options, interactions, *, intervention=None):
    """Exact cover by decimal hours including pair fees, then by intervention scope."""
    from fractions import Fraction

    names = list(options)
    if (
        not nodes
        or len(set(nodes)) != len(nodes)
        or any(
            not v[0] or len(set(v[0])) != len(v[0]) or not set(v[0]) <= set(nodes)
            for v in options.values()
        )
    ):
        raise ValueError("invalid graph")
    groups = [[i for i, key in enumerate(names) if node in options[key][0]] for node in nodes]
    prices = [options[key][1] for key in names]
    pairs = []
    for a, b, fee in interactions:
        pairs.append((names.index(a), names.index(b), len(prices), fee is None))
        prices.append(0 if fee is None else fee)
    if any(type(p) not in (int, float) or not math.isfinite(p) or p < 0 for p in prices):
        raise ValueError("invalid cover price")
    costs = [Fraction(str(p)) for p in prices]
    weights = _cover_weights(costs, names, options, intervention, nodes)
    chosen = _cover_milp(weights, groups, pairs)
    try:
        hours = float(sum(c for c, bit in zip(costs, chosen) if bit))
    except OverflowError as exc:
        raise ValueError("unrepresentable cover cost") from exc
    return dict(selected=[key for key, bit in zip(names, chosen) if bit], cost=hours)


EFFICIENCY = "pass_probability_per_card_second"


def _efficiency(success, first_cost, alternatives, *, first_pass_cost=0):
    """Optimize E[pass] / E[cost] for one fixed first trial on the GP draws.

    Dinkelbach iteration. Given the current rate, each failed first draw can
    either stop (column zero) or maximize conditional pass probability minus
    rate times extra cost. A successful first draw always stops.
    """
    success = np.asarray(success, dtype=bool)
    alternatives = sorted(alternatives, key=lambda a: a[0])
    probabilities = np.column_stack([np.zeros(len(success))] + [a[1] for a in alternatives])
    # A pass terminates screening and consumes that winner's validation
    # envelope once. On a miss only the screen itself was needed.
    screens = np.array([0.] + [a[0] for a in alternatives])
    validation = np.array([0.] + [a[2] if len(a) == 3 else 0 for a in alternatives])
    costs = screens + probabilities * validation
    upfront = first_cost + float(success.mean()) * first_pass_cost
    rate = float(success.mean()) / upfront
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
        expected = upfront + float(costs[np.arange(len(success)), chosen].mean())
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
           calibration=None, pass_costs=None):
    """ICM on signed SLA margins. successors[i][j] permits j after trying i.

    With no feasible second trial the two-step value reduces to the one-step
    probability. Every candidate uses the same standard-normal innovations.
    Providing card_seconds additionally ranks feasible policies by pass rate
    per expected card-second. The caller must supply the hard successor mask.
    """
    x, y, q = map(lambda a: np.asarray(a, float), (x, y, candidates))
    if len(x) != len(y) or len(x) < 2 or not len(q) or y.ndim != 2 or not y.shape[1]:
        raise ValueError("need paired observations and at least one candidate")
    if type(draws) is not int or draws < 1:
        raise ValueError("need a positive number of draws")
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
    if pass_costs is not None:
        if (card_seconds is None or len(pass_costs) != len(q)
                or not all(type(c) in (float, int) and np.isfinite(c) and c >= 0
                           for c in pass_costs)):
            raise ValueError("need a nonnegative pass cost for every priced screen")
    m = y.shape[1]
    tasks = np.atleast_2d(np.cov(y.T)) + .05*np.eye(m)
    def kernel(a, b):
        d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
        return np.kron(np.exp(-d2 / 2), tasks)
    cross = kernel(q, x)
    weights = np.linalg.solve(kernel(x, x)+.01*np.eye(y.size), cross.T).T
    mean = weights @ y.ravel()
    cov = kernel(q, q) + .01*np.eye(len(mean)) - weights @ cross.T
    # Independent designs for first outcomes and conditional noise. Generating
    # either within the loops would attach simulation noise to candidate order.
    rng = np.random.default_rng(seed)
    args = (m, _innovations(rng, draws, m), _innovations(rng, 128, m), successors, card_seconds, pass_costs)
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


def _innovations(rng, draws, m):
    """Mirror stratified half-normal magnitudes over every orthant that fits.

    The three-margin GP uses 16 points per orthant at the default 128 draws.
    Keep the requested sample count for small or non-divisible custom budgets.
    """
    groups, tail = divmod(draws, 1 << m)
    if not groups:
        return rng.standard_normal((draws, m))
    normal = NormalDist()
    levels = [normal.inv_cdf(.5 + .5 * (i + .5) / groups) for i in range(groups)]
    magnitudes = np.column_stack([rng.permutation(levels) for _ in range(m)])
    signs = 1 - 2 * ((np.arange(1 << m)[:, None] >> np.arange(m)) & 1)
    mirrored = (magnitudes[:, None, :] * signs).reshape(-1, m)
    return np.vstack((mirrored, rng.standard_normal((tail, m))))


def _match_union(probabilities, one, forward, union):
    """Align the mean on failed draws, preserving their conditional ordering."""
    # The forward union equals one + E[1{miss} p]. Shrink towards zero
    # or one only as far as necessary to reach the shared pair estimate.
    if union < forward:
        return probabilities * ((union - one) / (forward - one))
    if union > forward:
        return probabilities + (1 - probabilities) * ((union - forward) / (1 - forward))
    return probabilities


def _acquire(
    mean, cov, m, first, second, successors, card_seconds, pass_costs=None, *, details=False
):
    count = len(mean) // m
    indices = [np.arange(i * m, (i + 1) * m) for i in range(count)]
    blocks = [cov[np.ix_(idx, idx)] for idx in indices]
    deltas = [first @ np.linalg.cholesky(block).T for block in blocks]
    successes = [(mean[idx] + delta >= 0).all(axis=1) for idx, delta in zip(indices, deltas)]
    one = [float(success.mean()) for success in successes]

    def conditional(i, j):
        link = cov[np.ix_(indices[i], indices[j])]
        beta = np.linalg.solve(blocks[i], link)
        residual = blocks[j] - link.T @ beta
        noise = second @ np.linalg.cholesky(residual).T
        location = mean[indices[j]] + deltas[i] @ beta
        return (location[:, None, :] + noise >= 0).all(axis=2).mean(axis=1)

    values = [ok.astype(float) for ok in successes]
    unions = [[] for _ in indices]
    alternatives = [[] for _ in indices]
    for i in range(count):
        for j in range(i + 1, count):
            ij = successors is None or successors[i, j]
            ji = successors is None or successors[j, i]
            if not (ij or ji):
                continue
            if card_seconds is not None:
                # Stopping after a miss and the costs depend on direction.
                for a, b, allowed in ((i, j, ij), (j, i, ji)):
                    if allowed:
                        p = conditional(a, b)
                        values[a] = np.maximum(values[a], p)
                        terminal = pass_costs[b] if pass_costs is not None else 0
                        alternatives[a].append((card_seconds[b], p, terminal))
                continue

            # For a fixed pair P(A or B) is invariant to order. The reverse
            # conditional is a second estimate, never permission to run B -> A.
            p, q = conditional(i, j), conditional(j, i)
            left = float(np.maximum(successes[i], p).mean())
            right = float(np.maximum(successes[j], q).mean())
            union = min(1.0, one[i] + one[j], max(one[i], one[j], (left + right) / 2))
            for a, b, allowed, prob, forward in (
                (i, j, ij, p, left),
                (j, i, ji, q, right),
            ):
                if allowed:
                    adjusted = _match_union(prob, one[a], forward, union)
                    values[a] = np.maximum(values[a], adjusted)
                    unions[a].append(union)

    scores = []
    for i, idx in enumerate(indices):
        two = float(values[i].mean())
        if card_seconds is None:
            # Remove rounding drift, including exact ties for a single pair.
            if len(unions[i]) == 1:
                two = unions[i][0]
            elif unions[i]:
                ceiling = one[i] + math.fsum(u - one[i] for u in unions[i])
                two = max(max(unions[i]), min(1.0, ceiling, two))
        score = dict(index=i, margins=mean[idx].tolist(), one=one[i], two=two)
        if details:
            sd = np.sqrt(np.diag(blocks[i]))
            score.update(
                sd=sd.tolist(),
                task_pass_probability=[NormalDist().cdf(float(z)) for z in mean[idx] / sd],
            )
        if card_seconds is not None:
            score.update(
                _efficiency(
                    successes[i],
                    card_seconds[i],
                    alternatives[i],
                    first_pass_cost=pass_costs[i] if pass_costs is not None else 0,
                )
            )
        scores.append(score)
    if card_seconds is not None:
        return sorted(scores, key=lambda s: s[EFFICIENCY], reverse=True)
    return sorted(scores, key=lambda s: (s["two"], s["one"]), reverse=True)


def net_lower_bound(mean, sd, cost, *contributions):
    """Neutralize unresolved cancellation at the strict positive-gain gate."""
    width = 1.96 * sd
    raw = mean - width - cost
    if not math.isfinite(raw):
        return raw  # The caller rejects unrepresentable fits.
    # One representable step per operand, including any summands of the
    # updated mean. A fixed epsilon would erase small but resolved gains.
    resolution = sum(math.ulp(x) for x in (mean, width, cost, *contributions))
    return 0.0 if abs(raw) <= resolution else raw


def transfer(history, target, probes, noise, cost):
    """Bayesian linear regression. Rows are [features, benefit]; include intercept explicitly."""

    def scalar(value):
        # A JSON integer beyond int64 can otherwise turn a numeric input
        # into a NumPy object array and fail before an existing veto applies.
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not -sys.float_info.max <= value <= sys.float_info.max):
            raise ValueError("invalid transfer scalar")
        return float(value)

    noise, cost = scalar(noise), scalar(cost)
    t = np.asarray(target, float)
    if t.ndim != 1 or not t.size or not np.isfinite(t).all() or noise <= 0 or cost < 0:
        raise ValueError("invalid uncertainty or cost")
    variance = noise * noise
    if not np.isfinite(variance) or variance <= 0:
        raise FloatingPointError("unrepresentable observation variance")
    precision = np.eye(len(t))
    rhs = np.zeros(len(t))

    def update(features, gain):
        gain = scalar(gain)
        f = np.asarray(features, float)
        if f.shape != t.shape or not np.isfinite(f).all():
            raise ValueError("inconsistent features or gain")
        precision[:] += np.outer(f, f)/variance
        rhs[:] += f*gain/variance
        # If adding one is no longer representable, the unit prior may have
        # disappeared. Do not rank candidates using that overconfident fit.
        if np.any(np.spacing(precision.diagonal()) > 1):
            raise FloatingPointError("unit prior lost in transfer fit")

    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            for f, gain in history:
                update(f, gain)
            prior = float(t @ np.linalg.solve(precision, rhs))
            for gain in probes:
                update(t, gain)
            mu = float(t @ np.linalg.solve(precision, rhs))
            sd = float(np.sqrt(t @ np.linalg.solve(precision, t)))
    except np.linalg.LinAlgError as exc:
        raise FloatingPointError("unusable transfer precision") from exc
    lower = net_lower_bound(mu, sd, cost)
    if not np.isfinite([prior, mu, sd, lower]).all() or (sd == 0 and t.any()):
        raise FloatingPointError("unusable transfer moments")
    return dict(prior=prior, posterior=mu, sd=sd, net_lower=lower,
                route="canary" if len(probes) and lower > 0 else "review")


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

"""Predict the next screen's reserve from strictly earlier, closed, comparable trials."""

from fractions import Fraction
import math

from switch_screen_usage import ceil_ns
from switch_trial import digest, require

KEY = "screen_cost_quantile_bp"
PIN = "screen_cost_forecast_sha256"
SCALE = 10_000


def validate(bp):
    require(
        type(bp) is int and 0 < bp <= SCALE, "screen cost quantile must be 1..10000 basis points"
    )
    return bp


def _context(item):
    # The enclosing replay fixes the hardware, workload mix, controls, price,
    # checkpoints, repeats and runtime. Do not pool different execution paths.
    cfg = item["settings"]
    return digest(
        {
            k: cfg.get(k)
            for k in (
                "tp",
                "dp",
                "pp",
                "graph",
                "mtp",
                "gdn",
                "operator_sha256",
                "prefix_cache",
                "batch",
                "concurrency",
            )
        }
    )


class Forecasts:
    """Upper empirical order statistic. No exchangeability or coverage claim."""

    def __init__(self, bp, items, rows, settlement):
        self.bp = validate(bp)
        require(settlement is not None, "cost risk needs settled screen leases")
        paid = settlement["charged_ns"]
        require(len(paid) == len(rows), "unclosed cost observations")
        self.ratios = {}
        for row, cost in zip(rows, paid):
            item = items[row["candidate"]]
            quote = ceil_ns(item["card_seconds"])
            require(
                type(cost) is int
                and cost >= row["screen_usage"]["charged_ns"] >= quote > 0
                and row["screen_usage"]["quoted_ns"] == quote,
                "invalid paid screen history",
            )
            self.ratios.setdefault(_context(item), []).append(Fraction(cost, quote))
        for values in self.ratios.values():
            values.sort()

    def estimate(self, item):
        group = _context(item)
        values = self.ratios.get(group, ())
        n = len(values)
        target = ((n + 1) * self.bp + SCALE - 1) // SCALE
        rank = min(n, target)
        factor = values[rank - 1] if n else Fraction(1)
        quote = ceil_ns(item["card_seconds"])
        require(quote > 0, "invalid screen quote")
        return dict(
            context_sha256=group,
            quantile_bp=self.bp,
            matched=n,
            rank=rank,
            maximum_fallback=bool(n and target > n),
            quoted_ns=quote,
            reserve_ns=math.ceil(quote * factor),
        )


def compare(step, estimate, paid):
    """Score only the chosen trial. Its actual outcome never trains its own prediction."""
    decision = step["request"]
    if PIN in decision:
        require(digest(estimate) == decision[PIN], "different cost forecast at replay")
    available = step["screen_budget"]["remaining_ns"] - step["rewrite_validation"]["total_ns"]
    require(available >= estimate["quoted_ns"], "insufficient original screen balance")
    return dict(
        step=decision["step"],
        candidate=decision["candidate"],
        **estimate,
        paid_ns=paid,
        affordable_ns=available,
    )


def _score(rows, key, bp):
    deficits = [max(0, r["paid_ns"] - r[key]) for r in rows]
    surplus = [max(0, r[key] - r["paid_ns"]) for r in rows]
    deferred = [r for r in rows if r[key] > r["affordable_ns"]]
    return dict(
        observations=len(rows),
        underestimates=sum(x > 0 for x in deficits),
        underestimated_ns=sum(deficits),
        overreserved_ns=sum(surplus),
        # Integer numerator of mean quantile loss for this bp. Denominator is
        # shared across both forecasts and includes every logged opportunity.
        mean_pinball_ns=(
            (bp * sum(deficits) + (SCALE - bp) * sum(surplus)) / (SCALE * len(rows))
            if rows
            else None
        ),
        would_defer=len(deferred),
        would_defer_affordable=sum(r["paid_ns"] <= r["affordable_ns"] for r in deferred),
        admitted_shortfalls=sum(r[key] <= r["affordable_ns"] < r["paid_ns"] for r in rows),
    )


def report(records, bp, enabled):
    """Same observed prefixes only. No credit for unobserved alternative candidates."""
    return dict(
        schema="switch-screen-cost-audit/v1",
        enabled=enabled,
        quantile_bp=bp,
        scope="logged_screens_only",
        matched=sum(r["matched"] > 0 for r in records),
        fixed=_score(records, "quoted_ns", bp),
        risk=_score(records, "reserve_ns", bp),
        rows=records,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )

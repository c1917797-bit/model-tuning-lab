"""Predict the next screen's reserve from strictly earlier, closed, comparable trials."""

from fractions import Fraction
import math

from switch_screen_usage import ceil_ns
from switch_trial import digest, require

KEY = "screen_cost_quantile_bp"
REGIME = "screen_cost_regime"
PIN = "screen_cost_forecast_sha256"
SCALE = 10_000


def validate(bp):
    require(
        type(bp) is int and 0 < bp <= SCALE, "screen cost quantile must be 1..10000 basis points"
    )
    return bp


def regime_enabled(policy):
    active = policy.get(REGIME, False)
    require(type(active) is bool, "screen cost regime must be boolean")
    if active:
        validate(policy.get(KEY))
    return active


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
        failed = settlement.get("reprofile_failed_ns", [0] * len(rows))
        require(
            type(failed) in (tuple, list) and len(paid) == len(rows) == len(failed),
            "unclosed cost observations",
        )
        self.ratios = {}
        for row, total, loss in zip(rows, paid, failed):
            item = items[row["candidate"]]
            quote = ceil_ns(item["card_seconds"])
            require(
                type(total) is int
                and type(loss) is int
                and loss >= 0
                and total - loss >= row["screen_usage"]["charged_ns"] >= quote > 0
                and row["screen_usage"]["quoted_ns"] == quote,
                "invalid paid screen history",
            )
            self.ratios.setdefault(_context(item), []).append(Fraction(total - loss, quote))
        self.recent = {}
        for group, values in self.ratios.items():
            if len(values) >= 2:
                # Preserve the last two observations in this context BEFORE sorting.
                self.recent[group] = min(values[-2:])
            values.sort()

    def estimate(self, item, *, regime=False):
        require(type(regime) is bool, "screen cost regime must be boolean")
        group = _context(item)
        values = self.ratios.get(group, ())
        n = len(values)
        target = ((n + 1) * self.bp + SCALE - 1) // SCALE
        rank = min(n, target)
        factor = values[rank - 1] if n else Fraction(1)
        quote = ceil_ns(item["card_seconds"])
        require(quote > 0, "invalid screen quote")
        result = dict(
            context_sha256=group,
            quantile_bp=self.bp,
            matched=n,
            rank=rank,
            maximum_fallback=bool(n and target > n),
            quoted_ns=quote,
            reserve_ns=math.ceil(quote * factor),
        )
        if regime:
            # Cap one unsupported peak, but allow a sustained recent increase
            # to override a quantile dominated by older, cheaper measurements.
            supported = max(min(factor, values[-2]), self.recent[group]) if n >= 2 else factor
            result.update(
                quantile_reserve_ns=result["reserve_ns"],
                regime_basis="peak_capped"
                if supported < factor
                else "recent_pair"
                if supported > factor
                else "unchanged",
                reserve_ns=math.ceil(quote * supported),
            )
        return result

    def shadow(self, item, *, regime=False):
        """Freeze both forecasts before seeing the current measurement."""
        require(type(regime) is bool, "screen cost regime must be boolean")
        alternate = self.estimate(item, regime=True)
        return dict(active=alternate if regime else self.estimate(item), alternate=alternate)


def compare(step, estimate, paid, *, failure_ns=0):
    """Score only the chosen trial. Its actual outcome never trains its own prediction."""
    decision = step["request"]
    active = estimate.get("active", estimate)
    if PIN in decision:
        require(digest(active) == decision[PIN], "different cost forecast at replay")
    alternate = estimate.get("alternate", active)
    fields = dict(active)
    if "quantile_reserve_ns" in alternate:
        # Preserve the original meaning of reserve_ns throughout the audit,
        # even when the committed request used the third method.
        fields.update(
            reserve_ns=alternate["quantile_reserve_ns"],
            regime_reserve_ns=alternate["reserve_ns"],
            regime_basis=alternate["regime_basis"],
        )
    available = step["screen_budget"]["remaining_ns"] - step["rewrite_validation"]["total_ns"]
    require(available >= active["quoted_ns"], "insufficient original screen balance")
    require(
        type(paid) is int
        and paid >= active["quoted_ns"]
        and type(failure_ns) is int
        and failure_ns >= 0,
        "invalid paid screen or failed reprofile charge",
    )
    return dict(
        step=decision["step"],
        candidate=decision["candidate"],
        **fields,
        paid_ns=paid,
        failure_ns=failure_ns,
        total_paid_ns=paid + failure_ns,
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
        # shared across forecasts and includes every logged opportunity.
        mean_pinball_ns=(
            (bp * sum(deficits) + (SCALE - bp) * sum(surplus)) / (SCALE * len(rows))
            if rows
            else None
        ),
        would_defer=len(deferred),
        would_defer_affordable=sum(
            r.get("total_paid_ns", r["paid_ns"]) <= r["affordable_ns"] for r in deferred
        ),
        admitted_shortfalls=sum(
            r[key] <= r["affordable_ns"] < r.get("total_paid_ns", r["paid_ns"]) for r in rows
        ),
    )


def report(records, bp, enabled, *, regime=False):
    """Same observed prefixes only. No credit for unobserved alternative candidates."""
    complete = all("regime_reserve_ns" in r for r in records)
    require(type(regime) is bool and (not regime or (enabled and complete)), "invalid regime audit")
    return dict(
        schema="switch-screen-cost-audit/v1",
        enabled=enabled,
        regime_enabled=regime,
        quantile_bp=bp,
        scope="logged_screens_only",
        matched=sum(r["matched"] > 0 for r in records),
        fixed=_score(records, "quoted_ns", bp),
        risk=_score(records, "reserve_ns", bp),
        regime=_score(records, "regime_reserve_ns", bp) if complete else None,
        failure_ns=sum(r.get("failure_ns", 0) for r in records),
        total_paid_ns=sum(r.get("total_paid_ns", r["paid_ns"]) for r in records),
        rows=records,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )

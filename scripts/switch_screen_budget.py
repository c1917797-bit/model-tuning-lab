"""Card-time admission for a screening prefix and exactly one winning validation."""

from fractions import Fraction
import math

from switch_screen_usage import quote_ns
import switch_screen_prefix as prefix
from switch_trial import require
from switch_tuning import bound_sha, positive

NS = 10**9


def terminal_ns(quote):
    """Reserve both independent studies only on the successful screen branch."""
    require(type(quote) is dict, "invalid rewrite reservation")
    fixed = quote.get("total_ns")
    require(type(fixed) is int and fixed > 0, "invalid rewrite reservation")
    if "concurrent_reserve_ns" not in quote and "concurrent_review_sha256" not in quote:
        return fixed
    service = quote.get("concurrent_reserve_ns")
    require(
        type(service) is int and service > 0 and bound_sha(quote.get("concurrent_review_sha256")),
        "need the independent serving reserve and its review",
    )
    return fixed + service


def limit_ns(price):
    """Preserve the exact reviewed remainder even past float nanosecond precision."""
    require(positive(price["card_seconds"]), "invalid card-second budget")
    if "remaining_card_ns" in price:
        exact = price["remaining_card_ns"]
        require(
            type(exact) is int and exact > 0 and exact / NS == price["card_seconds"],
            "remaining screen budget drift",
        )
        return exact
    return math.floor(Fraction(str(price["card_seconds"])) * NS)


class Budget:
    def __init__(self, case, items, rows, *, settlement=None, quantile_bp=None, regime=False):
        price = case["price"]
        self.reserved = "rewrite_reserves_sha256" in case
        self.limit = limit_ns(price)
        self.charges = []
        for row in rows:
            quote = quote_ns(items[row["candidate"]])
            usage = row.get("screen_usage", {})
            recorded = usage.get("quoted_ns", quote)
            require(type(recorded) is int and recorded == quote, "screen quote drift")
            actual = usage.get("charged_ns", quote)
            require(type(actual) is int and actual >= quote, "screen usage below quote")
            self.charges.append(actual)
        self.spent = sum(self.charges)
        self.paid = self.spent
        self.left = self.limit - self.spent
        self.settlement = settlement
        require(
            (prefix.PIN in case) == (settlement is not None), "missing verified screening prefix"
        )
        if settlement is not None:
            require(
                self.reserved
                and self.spent + settlement["extra_ns"] == settlement["settled_spent_ns"],
                "screen floor and lease charges disagree",
            )
            self.left = prefix.available(self.limit, settlement) - settlement["settled_spent_ns"]
            self.paid = settlement["settled_spent_ns"] + settlement["diagnostic_ns"]
        # Forecasts constrain admission and acquisition only. Never debit a
        # prior conservative reserve instead of the replayed charges.
        self.forecasts = {}
        if quantile_bp is not None:
            from switch_screen_risk import Forecasts

            model = Forecasts(quantile_bp, items, rows, settlement)
            self.forecasts = {k: model.estimate(v, regime=regime) for k, v in items.items()}

    def screen(self, item):
        if self.forecasts:
            return self.forecasts[item["candidate"]]["reserve_ns"]
        return quote_ns(item)

    def terminal(self, item):
        if not self.reserved:
            return 0
        return terminal_ns(item["rewrite_reserve"])

    def completion(self, item):
        return self.screen(item) + self.terminal(item)

    def fits(self, *trials):
        # The second trial runs only after a miss. The first path was
        # independently checked with its own full validation charge.
        return sum(map(self.screen, trials[:-1])) + self.completion(trials[-1]) <= self.left

    def summary(self):
        return dict(
            limit_ns=self.limit,
            screen_charges_ns=self.charges,
            spent_ns=self.spent,
            remaining_ns=max(0, self.left),
            overrun_ns=max(0, -self.left),
            rewrite_reserved=self.reserved,
            measured_lease=self.settlement is not None and bool(self.charges),
            **({"settlement": self.settlement} if self.settlement is not None else {}),
        )

    def shortlist(self, ordered, remaining, efficient):
        if len(ordered) <= 12 or (remaining < 2 and not efficient):
            return ordered[:12]
        # With different terminal charges the successor graph is directed.
        # The two cheapest completions preserve an affordable successor
        # for every retained first draw, excluding the draw itself.
        cheap = sorted(ordered, key=self.completion)[:2]
        first = None
        if remaining >= 2:
            first = next(
                (x for x in ordered if any(x is not y and self.fits(x, y) for y in cheap)), None
            )
        if first is None and not efficient:
            return ordered[:12]
        keep = cheap if first is not None else cheap[:1]
        if self.reserved and first is not None and first not in keep:
            keep = keep + [first]
        return (keep + [x for x in ordered if x not in keep])[:12]

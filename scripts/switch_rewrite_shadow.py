"""Paired action audit on verified joint prefixes. No counterfactual receipts."""

from datetime import date

import switch_calibration as gp
from switch_planner import EFFICIENCY
from switch_rewrite_cutoff import _day
from switch_trial import digest, require

SCHEMA = "switch-rewrite-shadow/v1"


def _brief(decision):
    req = decision.get("request", {})
    return dict(
        action=decision["action"],
        candidate=req.get("candidate"),
        method=decision.get("method"),
        ranking_sha256=digest(decision.get("ranking", [])),
        continuation_floor=decision.get("continuation_floor"),
    )


class Shadow:
    """Compare two policies only while the actually observed actions agree.

    Retain the same quotes, leases, priors and observations. Removing fixed-batch
    deferrals can change the GP shortlist and the efficiency continuation floor
    even on a draw that selected the very same treatment.
    """

    def __init__(self, recall, before, *, calibration=False):
        self.before = _day(before)
        require(self.before <= date.today().isoformat(), "future shadow date")
        self.held = (recall or {}).get("held", {})
        self.draws = []
        self.diverged = False
        self.floor = None
        self.history = [] if calibration else None
        self._pending = None

    def capture(self, actual, draw):
        if self.diverged:
            return
        other = draw()
        paid = actual["screen_budget"]
        require(digest(paid) == digest(other["screen_budget"]), "different shadow budgets")
        reviewed, baseline = _brief(actual), _brief(other)
        changed = any(reviewed[k] != baseline[k] for k in ("candidate", "action"))
        if changed:
            change = "direct_hold" if baseline["candidate"] in self.held else "indirect"
        else:
            change = "method_only" if reviewed["method"] != baseline["method"] else "same"
        settlement = paid.get("settlement") or {}
        self.draws.append(
            dict(
                reviewed=reviewed,
                baseline=baseline,
                change=change,
                ranking_changed=reviewed["ranking_sha256"] != baseline["ranking_sha256"],
                budget_sha256=digest(paid),
                remaining_ns=paid["remaining_ns"],
                spent_ns=settlement.get("settled_spent_ns", paid["spent_ns"]),
                diagnostic_ns=settlement.get("diagnostic_ns", 0),
                interrupted_ns=settlement.get("interrupted_ns", 0),
                completed=len(paid["screen_charges_ns"]),
                interrupted=settlement.get("interrupted_count", 0),
            )
        )
        self.diverged = changed
        # A retry supersedes an interrupted draw; only a verified observation
        # below can advance the floor or the forecast history.
        self._pending = None if changed else other

    def advance(self, row):
        if self.diverged:
            return
        step = self._pending
        require(
            step is not None and step["request"]["candidate"] == row["candidate"],
            "different observed treatment in shadow",
        )
        self.floor = step["ranking"][0].get(EFFICIENCY) if step["method"] == "two" else None
        if self.history is not None:
            self.history.append(gp.observe(step, row))
        self._pending = None

    def summary(self):
        return dict(
            schema=SCHEMA,
            before=self.before,
            draws=self.draws.copy(),
            diverged=self.diverged,
            held_count=len(self.held),
            actual_savings_ns=None,
            service_evidence=False,
            quality_evidence=False,
            device_requested=False,
            deployment_permitted=False,
        )

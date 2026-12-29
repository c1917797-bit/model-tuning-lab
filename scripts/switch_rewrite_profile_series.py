"""Rebuild one profiling allocation from numbered, reviewed attempts before any retry."""

from pathlib import Path
import os
import re
import stat

import switch_query_rewrite as workload
import switch_rewrite_probe_usage as usage
import switch_rewrite_usage as leases
import switch_weight_files as local
from switch_trial import digest, require
from switch_tuning import bound_sha

BILL = "leases.json"
REVIEW = "review.json"
SCHEMA = "switch-rewrite-profile-series/v1"


def _directory(root):
    root = Path(root)
    require(
        not str(root).startswith(("//", "\\\\")) and (not root.drive or root.is_absolute()),
        "need a local profile directory",
    )
    root = Path(os.path.abspath(root))
    for folder in (*reversed(root.parents), root):
        info = folder.lstat()
        require(stat.S_ISDIR(info.st_mode) and local._plain(info), "untrusted profile directory")
    return root


def _load(root, name):
    path = root / name
    local._identity(path.lstat())
    return workload._load(path)


def directory_id(parent):
    """Pin a private allocation directory for live collection, without storing its path."""
    path = _directory(parent)
    info = path.stat()
    return digest([os.path.normcase(str(path)), info.st_dev, info.st_ino])


def check_directory(req, root):
    path = _directory(root)
    require(directory_id(path.parent) == req["folder_sha256"], "different profile budget directory")
    require(not (path / usage.FILE).exists(), "profile directory already claimed")


def read_bill(root):
    return _load(root, BILL)


class History:
    """A verified prefix, including all failed work. Never load a charge from a summary."""

    def __init__(self, req, pin, clock):
        budget = req["budget_sha256"]
        require(bound_sha(budget) and bound_sha(clock), "missing budget or clock identity")
        self.request = pin
        self.clock = clock
        self.seen = {pin, digest(req["plan"]), digest(req["price"])}
        for arm in req["plan"]["arms"].values():
            self.seen.add(digest(arm))
            self.seen.update(v for k, v in arm.items() if k.endswith("_sha256") and bound_sha(v))
        leases._claim(self.seen, budget)
        leases._claim(self.seen, req["folder_sha256"])
        leases._claim(self.seen, clock)
        self.pin = digest(
            dict(schema=SCHEMA, request_sha256=pin, budget_sha256=budget, clock_sha256=clock)
        )
        self.seen.add(self.pin)
        self.attempts = self.paid = self.actual = self.after = 0

    def _review(self, report, events, ledger, review):
        require(report["status"] != "complete" and report["attempts"], "expected failed profile")
        leases._fields(review, "attempt_sha256 review_sha256 reviewed_ns")
        at = review["reviewed_ns"]
        final = max(ledger["leases"][-1]["end_ns"], events[-1].get("observed_ns", 0))
        require(
            review["attempt_sha256"] == report["attempt_sha256"]
            and leases._number(at)
            and at > final,
            "review must bind full failed profile after both failure and release",
        )
        leases._claim(self.seen, review["review_sha256"])
        report.update(diagnostic_review_sha256=digest(review), reviewed_ns=at)

    def append(self, req, folder, *, executions=None):
        from switch_rewrite_probe import sequence

        local._identity((folder / usage.FILE).lstat())
        events = usage.read(folder)
        ledger = read_bill(folder)
        review = _load(folder, REVIEW)
        report = usage._verified(
            req, self.request, events, ledger=ledger, history=self, register=True
        )
        # A crash can separate the final accepted export from "done". The
        # journal is still incomplete evidence, but no scheduled export is left.
        require(
            report["status"] != "complete"
            and report["attempts"]
            and report["accepted"] < sum(1 for _ in sequence(req))
            and not report["prefix_deficit_ns"],
            "completed or invalid profile cannot be retried",
        )
        self._review(report, events, ledger, review)
        if executions is not None:
            executions.incident(events, ledger, review)
        self.pin = digest([self.pin, review])
        leases._claim(self.seen, self.pin)
        self.attempts += 1
        self.after = review["reviewed_ns"]
        self.paid += report["charged_floor_ns"]
        self.actual += report["lease_card_ns"]
        return report

    def balance(self, req):
        deficit = max(0, self.paid + req["quoted_ns"] - req["limit_ns"])
        return dict(
            schema=SCHEMA,
            request_sha256=self.request,
            history_sha256=self.pin,
            previous_attempts=self.attempts,
            previous_charged_ns=self.paid,
            previous_lease_card_ns=self.actual,
            limit_ns=req["limit_ns"],
            remaining_ns=max(0, req["limit_ns"] - self.paid),
            full_retry_ns=req["quoted_ns"],
            deficit_ns=deficit,
            fits=deficit == 0,
            retry_authorized=False,
            device_requested=False,
            deployment_permitted=False,
            performance_evidence=False,
        )

    def admit(self, req, pin, now):
        require(self.pin == pin, "different externally recorded profile history")
        require(self.after < now, "profile review must precede activation")
        require(self.balance(req)["fits"], "insufficient cumulative profiling budget")


def before(req, root, clock, *, executions=None):
    """Use only the original journals, resource bills and independent reviews."""
    import switch_rewrite_probe as probe

    pin = probe.check(req)
    root = _directory(root)
    match = re.fullmatch(r"pass([1-9][0-9]*)", root.name)
    require(match, "expected a numbered profile directory starting with pass1")
    history = History(req, pin, clock)
    for n in range(1, int(match[1])):
        folder = _directory(root.parent / f"pass{n}")
        history.append(req, folder, executions=executions)
    return history


def balance(req, root, clock):
    check_directory(req, root)
    history = before(req, root, clock)
    return history.balance(req)


def inspect(
    req, root, *, records=None, ledger=None, previous_sha256=None, executions=None, reviewed=False
):
    """Tie a final pass to every preceding failure even when only reviewing a bill."""
    bound = req.get("budget_sha256") is not None
    require(
        not reviewed or (bound and ledger is not None),
        "review requires a bound profile and its closed leases",
    )
    if bound:
        root = _directory(root)
        local._identity((root / usage.FILE).lstat())
    events = usage.read(root)
    if not bound:
        require(previous_sha256 is None, "missing profile budget")
        result = usage.verify(req, events, records=records, ledger=ledger)
        if executions is not None:
            executions.incident(events, ledger)
        return result
    require(events and type(events[0]) is dict, "missing profile header")
    history = before(req, root, events[0].get("clock_sha256"), executions=executions)
    if previous_sha256 is not None:
        require(history.pin == previous_sha256, "different externally recorded profile history")
    if ledger is not None:
        require(digest(ledger) == digest(read_bill(root)), "different current profile lease file")
    result = usage._verified(
        req,
        history.request,
        events,
        history=history,
        records=records,
        ledger=ledger,
        register=reviewed,
    )
    # Accounting a failed pass does not extend the retry history. In particular
    # a missing final marker after all exports cannot authorize another pass.
    review = _load(root, REVIEW) if reviewed else None
    if reviewed:
        history._review(result, events, ledger, review)
    if executions is not None:
        executions.incident(events, ledger, review)
    return result

"""Reprice each historical decision from the leases that had closed at that point."""

import switch_rewrite_separation as separation
import switch_rewrite_usage as usage
import switch_screen_leases
import switch_reprofile_recovery as recovery
from switch_trial import digest, require
from switch_tuning import bound_sha

PIN = "screen_allocation_sha256"
PREFIX = "screen_prefix_sha256"
SCHEMA = "switch-screen-allocation/v1"


def _snapshot(header, leases, failures):
    return digest(dict(header=header, leases=leases, screen_failures=failures))


def _summary(header, leases, failures, diagnostic_ns, charges):
    actual = [switch_screen_leases.duration(r) for r in leases]
    lost = [recovery.failed_ns(r) for r in leases]
    failed = sum((r["end_ns"] - r["start_ns"]) * r["devices"] for r in failures)
    require(len(charges) == len(actual), "incomplete screen settlement")
    charged = [max(a, b) + loss for a, b, loss in zip(actual, charges, lost)]
    return dict(
        header=header,
        prefix_sha256=_snapshot(header, leases, failures),
        diagnostic_ns=diagnostic_ns,
        actual_ns=[a + loss for a, loss in zip(actual, lost)],
        **(
            dict(reprofile_failed_ns=lost, reprofile_review=any(map(recovery.waiting, leases)))
            if any(lost)
            else {}
        ),
        charged_ns=charged,
        interrupted_ns=failed,
        interrupted_count=len(failures),
        settled_spent_ns=sum(charged) + failed,
        extra_ns=sum(charged) + failed - sum(charges),
    )


def available(limit, settlement):
    """Both the screening sublimit and the allocation cap apply, without duplicate charges."""
    return min(limit, settlement["header"]["limit_ns"] - settlement["diagnostic_ns"])


def interruption(attempt, index, request_sha256, after, seen):
    usage._fields(
        attempt,
        "lease_sha256 release_sha256 start_ns end_ns devices step request_sha256 "
        "failure_sha256 reason sample_proofs review_sha256 reviewed_ns",
    )
    require(
        usage._number(attempt["step"])
        and attempt["step"] == index
        and bound_sha(request_sha256)
        and attempt["request_sha256"] == request_sha256
        and attempt["reason"]
        in ("timeout", "oom", "activation", "engine", "interrupted", "release", "aborted"),
        "unbound interrupted screen",
    )
    start, end, at, devices = [attempt[k] for k in ("start_ns", "end_ns", "reviewed_ns", "devices")]
    require(
        all(usage._number(x) for x in (start, end, at, devices))
        and devices > 0
        and after <= start < end < at,
        "screen interruption must be released and reviewed before retry",
    )
    require(type(attempt["sample_proofs"]) is list, "missing interrupted proof list")
    for value in (attempt["failure_sha256"], attempt["review_sha256"], *attempt["sample_proofs"]):
        usage._claim(seen, value)
    return at + 1


class Prefix:
    """A pinned source with a forward-only cursor. Future lease values never enter a draw."""

    def __init__(self, case, reserves, count, source, pin, directory, model):
        require(
            type(source) is dict and bound_sha(pin) and digest(source) == pin,
            "need the independently recorded screen allocation",
        )
        usage._fields(source, "header leases screen_failures")
        header = self.header = source["header"]
        usage._fields(
            header,
            "schema allocation_sha256 hardware_sha256 clock_sha256 limit_ns "
            "rewrite_reserves_sha256 diagnostic_sha256"
            + (" " + separation.REVIEW_PIN if separation.REVIEW_PIN in header else ""),
        )
        require(
            reserves is not None
            and case.get(PIN) == digest(header)
            and header["schema"] == SCHEMA
            and usage._number(header["limit_ns"])
            and header["limit_ns"] > 0
            and header["rewrite_reserves_sha256"] == case["rewrite_reserves_sha256"],
            "different screen allocation header or candidate book",
        )
        plan = reserves["entries"][0]["plan"]
        require(
            header["hardware_sha256"] == plan["arms"]["new_native"]["hardware_sha256"],
            "different screen allocation hardware",
        )
        self.leases, self.failures = source["leases"], source["screen_failures"]
        require(
            type(self.leases) is list and len(self.leases) == count and type(self.failures) is list,
            "require exactly one closed lease per completed screen",
        )
        self.claimed = set()
        for key in (
            "allocation_sha256",
            "hardware_sha256",
            "clock_sha256",
            "rewrite_reserves_sha256",
        ):
            usage._claim(self.claimed, header[key])
        self.charges = []
        self.allow_reprofile = case["price"].get("reprofile_s", 0) > 0
        self.failed = 0
        self.after = 0
        self.diagnostic_ns = 0
        identity = header["diagnostic_sha256"]
        require(
            separation.PIN not in case or case[separation.PIN] == identity, "wrong selected profile"
        )
        if identity is None:
            separation.check_review_pin(header, None)
            require(directory is None and model is None, "unbound prior diagnostic")
        else:
            index, kind, account = separation._profile(plan, directory, identity, model)
            separation.check_review_pin(header, account[separation.REVIEW_PIN])
            require(
                index.windows
                and not index.unbound_releases
                and not account["pending_review"]
                and not account["prefix_deficit_ns"]
                and account["actual_ns"] is not None
                and account["charged_ns"] <= account["limit_ns"]
                and (kind == "complete" or separation.PIN not in case),
                "unsettled, unreviewed or over-budget prior diagnostic",
            )
            require(
                all(clock == header["clock_sha256"] for _, clock, _, _ in index.windows)
                and self.claimed.isdisjoint(index.ids),
                "different diagnostic clock or reused identity",
            )
            self.claimed.update(index.ids)
            self.claimed.update(index.aliases)
            self.after = max(
                max(row[3] for row in index.windows), (account["reviewed_ns"] or -1) + 1
            )
            self.diagnostic_ns = account["charged_ns"]

    def snapshot(self):
        return _summary(
            self.header,
            self.leases[: len(self.charges)],
            self.failures[: self.failed],
            self.diagnostic_ns,
            self.charges,
        )

    def select(self, draw, seen):
        while self.failed < len(self.failures):
            failure = self.failures[self.failed]
            require(
                type(failure) is dict
                and usage._number(failure.get("step"))
                and failure["step"] >= len(self.charges),
                "reordered interrupted screens",
            )
            if failure["step"] > len(self.charges):
                break
            before = draw(self.snapshot())
            require(before["action"] == "screen", "no trial permitted before interruption")
            self.after = interruption(
                failure, len(self.charges), digest(before["request"]), self.after, self.claimed
            )
            for key in ("lease_sha256", "release_sha256"):
                usage._claim(self.claimed, failure[key])
            require(seen.isdisjoint(self.claimed), "screen reuses earlier execution proof")
            self.failed += 1
        if len(self.charges) == len(self.leases):
            require(self.failed == len(self.failures), "unbound later screen interruption")
        return draw(self.snapshot())

    def close(self, req, row, receipt, seen):
        lease = self.leases[len(self.charges)]
        checked = switch_screen_leases.verify_step(
            req,
            row,
            separation.identities(receipt),
            lease,
            hardware_sha256=self.header["hardware_sha256"],
            clock_sha256=self.header["clock_sha256"],
            receipt=receipt,
        )
        require(
            lease["start_ns"] >= self.after and checked["activation_floor_checked"],
            "overlap or missing per-activation screen clocks",
        )
        for key in ("lease_sha256", "release_sha256"):
            usage._claim(self.claimed, lease[key])
        if "reprofile" in lease or recovery.FAILURES in lease:
            require(self.allow_reprofile, "missing reprofile quote")
        if recovery.FAILURES in lease:
            recovery.verify_chain(
                self.header, self.leases[: len(self.charges) + 1], self.failures[: self.failed]
            )
            for attempt in lease[recovery.FAILURES]:
                for key in ("lease_sha256", "release_sha256"):
                    usage._claim(self.claimed, attempt[key])
            for proof in recovery.proofs(lease):
                usage._claim(self.claimed, proof)
        if "reprofile" in lease:
            for key in ("lease_sha256", "release_sha256", "after_profile_sha256"):
                usage._claim(self.claimed, lease["reprofile"][key])
        require(seen.isdisjoint(self.claimed), "screen reuses earlier execution proof")
        self.after = recovery.cursor(lease)
        self.charges.append(row["screen_usage"]["charged_ns"])


def start(case, reserves, receipts, source, pin, directory, model):
    if PIN not in case:
        require(
            all(v is None for v in (source, pin, directory, model)), "unbound screen allocation"
        )
        return None
    return Prefix(case, reserves, len(receipts), source, pin, directory, model)


def handoff(result, budget):
    """No repriced handoff can be downgraded to the legacy floor-only calculation."""
    state = budget.get("settlement")
    if state is None:
        require(
            not any(PREFIX in r for r in result["requests"]) and not budget["measured_lease"],
            "lost screen allocation",
        )
        return budget["limit_ns"] - budget["spent_ns"]
    require(
        all(bound_sha(r.get(PREFIX)) for r in result["requests"])
        and budget["measured_lease"] is True
        and state["settled_spent_ns"] == budget["spent_ns"] + state["extra_ns"]
        and state["extra_ns"] >= 0,
        "inconsistent settled screen costs",
    )
    return available(budget["limit_ns"], state) - state["settled_spent_ns"]


def final_check(decision, manifest, leases, diagnostic_ns):
    """Reconstruct every prefix and reprice from the final independently pinned task inputs."""
    budget = decision["decision"]["screen_budget"]
    state = budget.get("settlement")
    if state is None:
        return False
    header = state["header"]
    separation.check_review_pin(header, manifest.get(separation.REVIEW_PIN))
    for field in (
        "hardware_sha256",
        "clock_sha256",
        "limit_ns",
        "allocation_sha256",
        "diagnostic_sha256",
    ):
        require(header[field] == manifest[field], "different allocation at handoff")
    failures = manifest["screen_failures"]
    expected = _summary(header, leases, failures, diagnostic_ns, budget["screen_charges_ns"])
    require(digest(state) == digest(expected), "changed screen leases or prior charges at handoff")
    for i, req in enumerate(decision["requests"]):
        prefix = [f for f in failures if f["step"] <= i]
        recovery.verify_chain(header, leases[: i + 1], prefix)
        require(
            req.get(PREFIX) == _snapshot(header, leases[:i], prefix),
            "changed screen decision prefix",
        )
    return True

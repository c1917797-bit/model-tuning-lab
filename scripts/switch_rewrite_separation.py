"""Prevent one execution from funding a screen, independent profile and fixed benchmark."""

import switch_rewrite_usage as usage
from switch_trial import digest, require
from switch_tuning import bound_sha

PIN = "rewrite_profile_sha256"
REVIEW_PIN = "diagnostic_review_sha256"


def check_review_pin(metadata, expected):
    """A pending pass has no review field. A reviewed pass binds all three fields."""
    require(
        (REVIEW_PIN in metadata) == (expected is not None) and metadata.get(REVIEW_PIN) == expected,
        "missing or different diagnostic review",
    )


def fingerprint(value):
    return digest(["switch-rewrite-proof/v1", value])


def _group(row):
    # A sampled group may be moved to another batch or receive new labels.
    # Absolute times, observed token delivery and per-rank work survive relabelling.
    return digest([row["start_ns"], row["requests"], row["execution"]["ranks"]])


class Executions:
    """Private, rebuilt in the same pass that verifies the originals. Never serialize this."""

    def __init__(self):
        self.ids = set()
        self.aliases = set()
        self.windows = []
        self.review_windows = []
        self.leases = []
        self.groups = set()
        self.unbound_releases = 0

    def _leases(self, leases):
        for entry in leases:
            self.leases.append(entry)
            self.ids.add(entry["lease_sha256"])
            if "release_sha256" in entry:
                self.ids.add(entry["release_sha256"])
            else:
                self.unbound_releases += 1
            self.windows.append(
                (
                    entry["hardware_sha256"],
                    entry["clock_sha256"],
                    entry["start_ns"],
                    entry["end_ns"],
                )
            )

    def incident(self, events, ledger, review=None):
        for event in events:
            for field in ("sample_sha256", "activation_sha256", "record_sha256"):
                if field in event:
                    self.ids.add(event[field])
        if ledger is not None:
            self._leases(ledger["leases"])
        if review is not None:
            self.ids.add(review["review_sha256"])
            self.ids.add(digest(review))
            # History.append verified both endpoints. A subsequent successful
            # pass must not erase the wait after an earlier failed pass.
            self.review_windows.append((ledger["leases"][-1]["end_ns"], review["reviewed_ns"]))

    def arm(self, arm, *, groups=True):
        self.ids.update([arm["sample_sha256"], arm["activation_sha256"]])
        if "sample_nonce" in arm:
            self.ids.add(arm["sample_nonce"])
            # An interrupted activation may have logged only its purpose-bound ID.
            opposite = "msprof" if arm["measurement_purpose"] == "benchmark" else "benchmark"
            self.aliases.add(
                usage.metrics.sample_id(arm["arm_sha256"], opposite, arm["sample_nonce"])
            )
            if groups:
                self.groups.update(_group(g) for g in arm["groups"])

    def formal(self, receipts, ledger, failures, *, groups):
        for _, _, _, arm in usage._arms(receipts):
            self.arm(arm, groups=groups)
        if ledger is not None:
            self._leases(ledger["leases"])
        if failures is not None:
            self.ids.update(r["review_sha256"] for r in failures["reviews"])
            for item in failures["attempts"]:
                self.ids.add(item["failure_sha256"])
                self._leases(item["leases"])
                for lease in item["leases"]:
                    for sample in lease["samples"]:
                        self.ids.add(sample["sample_sha256"])
                        if sample["activation_sha256"] is not None:
                            self.ids.add(sample["activation_sha256"])

    def fingerprints(self):
        return sorted(map(fingerprint, self.ids))

    def compare(self, other):
        require(
            self.ids.isdisjoint(other.ids | other.aliases) and self.aliases.isdisjoint(other.ids),
            "execution proof reused across measurement purposes",
        )
        require(
            self.groups.isdisjoint(other.groups), "worker group reused across measurement purposes"
        )
        for device, clock, start, end in self.windows:
            for hardware, origin, left, right in other.windows:
                if hardware == device:
                    require(clock == origin, "unverified cross-purpose lease clock")
                    require(end <= left or right <= start, "overlapping cross-purpose leases")


def identities(receipt):
    return [
        [arm["sample_id"], arm["rank_proofs"]]
        for cell in receipt["cells"]
        for pair in cell["pairs"]
        for arm in pair
    ]


def check_screen(profile, proofs):
    if profile.get("source") == "rewrite_msprof":
        keys = profile.get("execution_fingerprints")
        require(
            type(keys) is list and keys and all(map(bound_sha, keys)),
            "need replayed profile execution identities",
        )
        require(set(keys).isdisjoint(map(fingerprint, proofs)), "screen reuses profiling proof")


def screen(decision):
    """Check all paired warmups, measurements and ranks, not only the winning step."""
    confirmed = set()
    rows = decision["observations"]
    batches = decision.get("screen_proofs")
    require(
        type(batches) is list and len(batches) == len(rows) == len(decision["requests"]) and rows,
        "missing screen proofs",
    )
    previous = []
    for row, request, batch in zip(rows, decision["requests"], batches):
        require(
            type(batch) is list
            and batch
            and digest(batch) == row["evidence"]
            and request["step"] == len(previous)
            and request["previous"] == previous
            and row["candidate"] == request["candidate"] == digest(request["treatment"])
            and request.get(PIN) == decision.get(PIN)
            and row["request_sha256"] == digest(request),
            "different screen proof or diagnostic binding",
        )
        previous.append(dict(identity=row["evidence"], content=row["content_sha256"]))
        by_arm = row["screen_usage"]["by_arm"]
        counts = []
        for side in ("control", "treatment"):
            cfg = request[side]
            count = cfg["tp"] * cfg["dp"] * cfg["pp"]
            require(
                count == by_arm[side]["cards"] and len(batch) == 2 * by_arm[side]["activations"],
                "incomplete screen activations",
            )
            counts.append(count)
        # Each pair can be AB or BA, but must contain exactly one of each topology.
        pair = []
        for sid, ranks in batch:
            require(
                type(ranks) is dict
                and ranks
                and ranks.keys() == {str(i) for i in range(len(ranks))},
                "missing screen ranks",
            )
            pair.append(len(ranks))
            if len(pair) == 2:
                require(sorted(pair) == sorted(counts), "different screen topology")
                pair.clear()
            for value in (sid, *ranks.values()):
                require(bound_sha(value) and value not in confirmed, "screen proof repeated")
                confirmed.add(value)
    require(decision.get("verified_ids") == sorted(confirmed), "changed verified screen identities")
    return confirmed


def _profile(plan, directory, pin, model):
    import switch_rewrite_msprof as link
    import switch_rewrite_profile_series as series
    from switch_rewrite_budget import control_pin

    require(bound_sha(pin) and directory is not None, "pinned diagnostic directory required")
    root = series._directory(directory)
    source = root / link.probe.MANIFEST
    index = Executions()
    pending_review = False
    if source.is_file():
        bundle = series._load(root, link.probe.MANIFEST)
        require(digest(bundle) == pin, "different diagnostic bundle")
        req = bundle["request"]
        data = link.replay(bundle, root, model_path=model, executions=index)
        require(data["lease_verified"] or data["synthetic"], "unsettled profiling leases")
        kind = "complete"
    else:
        # A failed pass can still occupy a lease without producing a bundle.
        req = series._load(root.parent, "probe.json")
        ledger = series.read_bill(root)
        pending_review = not (root / series.REVIEW).is_file()
        data = series.inspect(
            req, root, ledger=ledger, executions=index, reviewed=not pending_review
        )
        require(
            req.get("budget_sha256") is not None
            and data["attempts"]
            and data["status"] != "complete"
            and data["attempt_sha256"] == pin,
            "expected the pinned failed diagnostic",
        )
        kind = "failed"
    require(control_pin(plan) == control_pin(req["plan"]), "different diagnostic control")
    return (
        index,
        kind,
        dict(
            actual_ns=data.get("total_lease_card_ns"),
            charged_ns=data.get("total_charged_ns"),
            limit_ns=req["limit_ns"],
            prefix_deficit_ns=data.get("prefix_deficit_ns", 0),
            pending_review=pending_review,
            reviewed_ns=data.get("reviewed_ns") if kind == "failed" else None,
            diagnostic_review_sha256=data.get(REVIEW_PIN) if kind == "failed" else None,
        ),
    )


def audit(
    plan,
    receipts,
    ledger,
    failures,
    decision,
    directory,
    pin,
    model,
    *,
    blocked=None,
    inventory=None,
    check_groups=False,
):
    """Compare only after formal receipts, ledger, failures and handoff have been replayed."""
    selected = decision.get(PIN) if decision else None
    if selected is not None:
        require(pin is None or pin == selected, "different selected diagnostic")
        pin = selected
    require(
        directory is not None or (pin is None and model is None), "missing diagnostic directory"
    )
    screens = screen(decision) if decision is not None else set()
    profile, kind, charges = (
        (Executions(), None, None) if directory is None else _profile(plan, directory, pin, model)
    )
    if selected is not None:
        require(kind == "complete", "failed diagnostic cannot guide screening")
    formal = Executions()
    formal.formal(receipts, ledger, failures, groups=check_groups or bool(profile.groups))
    require(
        screens.isdisjoint(formal.ids) and screens.isdisjoint(profile.ids),
        "screen reuses a benchmark or profiling proof",
    )
    formal.compare(profile)
    if directory is not None and plan["scope"] == "offline_engine":
        require(not formal.unbound_releases, "independent benchmark release proof required")
    if blocked is not None:
        blocked.update(screens | profile.ids | formal.ids)
    if inventory is not None:
        inventory.update(profile=profile, formal=formal, screens=screens, diagnostic=charges)
    return dict(
        diagnostic_sha256=pin,
        diagnostic_kind=kind,
        **({REVIEW_PIN: charges[REVIEW_PIN]} if charges and charges[REVIEW_PIN] else {}),
        screen_proofs=len(screens),
        benchmark_proofs=len(formal.ids),
        profile_proofs=len(profile.ids),
        benchmark_leases=len(formal.windows),
        profile_leases=len(profile.windows),
        unbound_benchmark_releases=formal.unbound_releases,
        compared_execution_groups=bool(formal.groups and profile.groups),
        compared_lease_windows=bool(formal.windows and profile.windows),
        screen_lease_verified=False,
        device_requested=False,
        deployment_permitted=False,
    )

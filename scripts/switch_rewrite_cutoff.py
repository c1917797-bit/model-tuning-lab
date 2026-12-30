"""Freeze only dated, independently pinned fixed-batch reviews known before a day."""

from datetime import date

from switch_trial import digest, require
from switch_tuning import bound_sha


_BASE = {"observation_sha256", "reviewer_sha256", "disposition", "quality_rejection_sha256"}
_DATED = _BASE | {"observed_on", "reviewed_on"}


def _day(value):
    # Python 3.11+ also accepts compact and ISO week dates. Keep one spelling
    # in both the review digest and chronological comparisons on all versions.
    require(
        type(value) is str and len(value) == 10 and date.fromisoformat(value).isoformat() == value,
        "expected YYYY-MM-DD",
    )
    return value


def validate(review):
    """Return the first day both events are known, or None for a legacy review."""
    require(
        type(review) is dict and review.keys() in (_BASE, _DATED),
        "expected a legacy review or both observed_on and reviewed_on",
    )
    if "observed_on" not in review:
        return None
    observed = _day(review["observed_on"])
    reviewed = _day(review["reviewed_on"])
    require(observed <= reviewed, "review precedes fixed-batch observation")
    return reviewed


def visible(reviews, *, before=None, today=None):
    """Project an import onto the available history before counting or hashing it.

    Check the independent date commitment even for excluded rows. Leave the
    original visible envelopes (including optional quality evidence) intact for
    the existing scope, provenance, quality and duplicate checks. No excluded
    count or fingerprint belongs in a frozen book, even when nothing survived.
    """
    cutoff = _day(before) if before is not None else None
    current = date.today().isoformat() if today is None else _day(today)
    if reviews is None:
        return None
    require(type(reviews) is list and reviews, "invalid review count")
    selected = []
    for entry in reviews:
        require(type(entry) is dict, "expected a fixed-batch review envelope")
        review, pin = entry.get("review"), entry.get("review_sha256")
        require(
            type(review) is dict
            and bound_sha(pin)
            and digest(review) == pin
            and type(entry.get("observation")) is dict
            and review.get("observation_sha256") == digest(entry["observation"]),
            "missing or changed independent review",
        )
        available = validate(review)
        if cutoff is not None and (available is None or available >= cutoff):
            continue
        require(available is None or available <= current, "future fixed-batch review")
        selected.append(entry)
    return selected or None


def require_visible(reviews, *, before, today=None):
    """A previously committed book must already be clean. Never re-pin it in place."""
    selected = visible(reviews, before=before, today=today)
    require(
        reviews is None or (selected is not None and len(selected) == len(reviews)),
        "fixed-batch reviews outside historical holdout, rebuild reserves with --before",
    )


def releases(reviews):
    """Earliest valid start per monotonic clock, only after book/recall verification.

    All visible reviews can change a draw, including vetoes on a different
    candidate. Legacy observations without a clock contribute no numeric bound.
    """
    floors = {}
    for row in reviews:
        observation = row["observation"]
        clock = observation.get("clock_sha256")
        if clock is None:
            continue
        end = observation["released_ns"]
        if "quality" in row:
            # rejection() already checked both service lifetimes on this clock.
            arms = row["quality"]["execution"]["arms"]
            end = max(end, *(arm["end_ns"] for arm in arms.values()))
        floors[clock] = max(floors.get(clock, 0), end)
    return floors


def check_starts(floors, leases, *, clock=None):
    """Verify bound leases. Independent diagnostics can predate the decision."""
    for lease in leases:
        if lease.get("purpose") == "diagnostic":
            continue
        source = lease["clock_sha256"] if clock is None else clock
        require(
            lease["start_ns"] >= floors.get(source, 0),
            "execution precedes a previous fixed-batch release or the reviewed prefix",
        )

"""Freeze applicable negative results before pricing a new study's first screen."""

import json
from pathlib import Path

from switch_checkpoint import _unique
from switch_screen_prefix import PIN
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


KEY = "cycle_vetoes"
SOURCES = ("fixed", "public")


def _keys(values):
    require(
        type(values) is list
        and all(bound_sha(k) for k in values)
        and values == sorted(set(values)),
        "invalid cycle veto source",
    )
    return set(values)


def current(history, runtime, case, review, quotes):
    """Only the verified pair history and the host's public-quality store can veto."""
    reader = getattr(runtime, "public_vetoes", None)
    require(reader is None or callable(reader), "invalid public veto reader")
    public = _keys(reader() if reader is not None else [])
    fixed = _keys(history["withheld_configs"])
    # Pair history can include configurations outside this particular review.
    # A host public verdict, by contrast, was filed under the exact review.
    require(public <= set(quotes), "public veto outside reviewed candidates")
    return dict(
        review_sha256=review,
        case_sha256=digest(case),
        fixed=sorted(fixed.intersection(quotes)),
        public=sorted(public),
    )


def _validate(snapshot, case, review):
    require(
        type(snapshot) is dict
        and snapshot.keys() == {"review_sha256", "case_sha256", *SOURCES}
        and bound_sha(review)
        and snapshot["review_sha256"] == review
        and snapshot["case_sha256"] == digest(case),
        "changed cycle veto scope",
    )
    return _keys(snapshot["fixed"]) | _keys(snapshot["public"])


def screen_scope(header, case, review):
    """Only the verified allocation balance can change after the baseline."""
    snapshot = header[KEY]
    original = header["initial_screen_header_sha256"]
    before = dict(case)
    if original is not None:
        require(bound_sha(original) and bound_sha(case.get(PIN)), "lost screening grant")
        before[PIN] = original
    _validate(snapshot, before, review)
    return dict(snapshot, case_sha256=digest(case))


def _header(base):
    folder = base / "screen"
    path = folder / "00000000.json"
    require(not folder.is_symlink() and not path.is_symlink(), "linked cycle veto history")
    if not path.exists():
        return None
    require(path.is_file(), "missing cycle veto header")
    row = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    require(type(row) is dict, "malformed cycle veto header")
    pin = row.pop("sha256", None)
    header = row.get("value")
    require(
        row.keys() == {"kind", "value", "previous"}
        and row["kind"] == "header"
        and row["previous"] is None
        and digest(row) == pin
        and type(header) is dict
        and header.get("schema") == "switch-engine-cycle/v1"
        and header.get("study") == base.name
        and type(header.get("scripts")) is dict
        and header["scripts"].get("cycle_veto") == script_id("switch_cycle_veto.py")
        and type(header.get(KEY)) is dict,
        "changed cycle veto header",
    )
    return header


def freeze(base, live, case, review):
    # _Log also verifies the entire chain and the externally supplied head.
    # Newly observed failures must not alter an already paid prefix.
    stored = _header(base)
    snapshot = live if stored is None else stored[KEY]
    blocked = _validate(live, case, review)
    _validate(snapshot, case, review)
    for source in SOURCES:
        require(set(snapshot[source]) <= set(live[source]), "lost cycle veto evidence")
    return snapshot, blocked


def policy_fields(snapshot):
    return {KEY: snapshot} if any(snapshot[source] for source in SOURCES) else {}


def held(case, policy):
    """Never use a previous failure as a label or a resource debit."""
    snapshot = policy[KEY]
    require(
        policy["scope"] == "offline"
        and policy["case_sha256"] == digest(case)
        and bound_sha(case.get("rewrite_reserves_sha256"))
        and type(snapshot) is dict,
        "cycle veto requires an offline reserved screen",
    )
    blocked = _validate(snapshot, case, snapshot.get("review_sha256"))
    require(blocked, "empty cycle veto policy")
    return {k: "previous fixed-batch or public quality failure" for k in sorted(blocked)}


def verify_dispatch(tuning, case, review, quotes):
    """Authorize no redirection via caller-provided ranked policy fields."""
    supplied = (tuning.get("policy") or {}).get(KEY)
    path = Path(tuning["profile_dir"])
    if path.name != "baseline" or path.parent.parent.name != "studies":
        require(supplied is None, "cycle veto without a private study")
        return
    from switch_large_cycle import _Log

    header = _header(path.parent)
    require(header is not None, "missing cycle veto history")
    log = _Log(path.parent / "screen", header, None, False)
    require(
        log.take("baseline_started") == header[KEY]["case_sha256"]
        and log.take("baseline")["screen_case_sha256"] == digest(case),
        "different dispatch baseline or paid screening grant",
    )
    snapshot = screen_scope(header, case, review)
    blocked = _validate(snapshot, case, review)
    require(
        blocked <= set(quotes) and digest(supplied) == digest(policy_fields(snapshot).get(KEY)),
        "different dispatch veto policy",
    )

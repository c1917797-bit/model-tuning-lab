"""Verify trace coverage before comparing digests. No tensor or framework imports."""
from pathlib import Path
import re


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _contract():
    # Read the staged observer declaration without executing its device code.
    src = Path(__file__).with_name("observe_gdn.py.inc").read_text(encoding="utf-8")
    layers = re.search(r"layers\\\.\(([\d|]+)\)\\\.", src)
    anchors = re.search(r"anchors\s*=\s*\(([\d,\s]+)\)", src)
    _check(layers and anchors, "unrecognized GDN observer contract")
    selected = tuple(map(int, layers[1].split("|")))
    windows = tuple(int(k) for k in anchors[1].split(",") if k.strip())
    _check(len(set(selected)) == len(selected) and len(set(windows)) == len(windows)
           and windows and all(0 <= k <= 32768 - 64 for k in windows), "invalid GDN observer contract")
    return selected, windows


LAYERS, ANCHORS = _contract()
PARTS = ("qkv", "b", "a", "core")
RANKS = range(4)


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-fA-F0-9]{64}", value) is not None


def _spans(case, start, name):
    """Use actual sampled rows, including partial-prefill steps with pos <= 0."""
    spans = {}
    cursor = start
    for pos, batch, slot in case["steps"]:
        _check(type(slot) is int and 0 <= slot < len(batch), "sample slot " + name)
        q, row, left, n = batch[slot]
        _check(q == case["q"] and row == slot and type(left) is int and type(n) is int
               and n > 0 and pos == left + n - 32768 + 1, "sample geometry " + name)
        if left >= 32768:
            continue
        _check(left == cursor and left + n <= 32768, "gap or overlap in prefill " + name)
        cursor = left + n
        # A window crossing an actual chunk boundary was not hashed by the observer.
        # Do not infer it from adjacent hashes, even for an aligned comparison arm.
        covered = {k for k in ANCHORS if left <= k and k + 64 <= cursor}
        offset = sum(r[3] for r in batch[:slot])
        spans[left] = (n, offset, covered)
    _check(cursor == 32768 and spans, "incomplete prefill " + name)
    return spans


def _events(case, spans, name):
    """Check individual event provenance if retained by audit_free.load_run."""
    seen = set()
    for e in case["_core_events"]:
        key = (e["rank"], e["layer"], e["start"])
        _check(key not in seen and e["start"] in spans and e["id"] == case["rid"],
               "misbound or duplicate core event " + name)
        seen.add(key)
        n, offset, anchors = spans[e["start"]]
        _check(e["n"] == n and e["offset"] == offset and offset + n <= e["width"]
               and set(e["parts"]) == set(PARTS), "core row mismatch " + name)
        for part, values in e["parts"].items():
            _check(set(values) == {str(k) for k in anchors}, "misplaced GDN window " + name)
            for k, h in values.items():
                _check(case["parts"].get((e["layer"], part, int(k), e["rank"])) == h,
                       "unbound GDN digest " + name)
    _check(seen == {(rank, layer, left) for rank in RANKS for layer in LAYERS for left in spans},
           "incomplete core events " + name)


def validate(cases, la):
    """Reject missing/corrupt observations, independent of cross-arm numerical equality."""
    _check(la["arm"] in ("A", "B") and any(c["q"] == 30 for c in cases.values()),
           "missing target or arm")
    for name, case in cases.items():
        limit = min(5, len(case["ids"]))
        top = case["top"]
        _check(limit > 0 and all(type(k) is int for k in top)
               and set(top) == set(range(1, limit + 1)), "logit positions " + name)
        _check(all(_digest(v[0]) for v in top.values()), "invalid logit digest " + name)
        if case["q"] != 30:
            _check(not (case["parts"] or case["geometry"] or case.get("_core_events")),
                   "unexpected core observations " + name)
            continue
        hot = la["arm"] == "B" and name.startswith(("hot-", "first-", "second-"))
        spans = _spans(case, 16384 if hot else 0, name)
        geometry = case["geometry"]
        _check(len(geometry) == len(spans), "missing core geometry " + name)
        for (start, n, offset, width, _), (left, (length, expected_offset, _)) in zip(geometry, spans.items()):
            _check((start, n, offset) == (left, length, expected_offset) and 0 <= offset <= width - n,
                   "core geometry mismatch " + name)
        anchors = set().union(*(value[2] for value in spans.values()))
        expected = {(layer, part, k, rank) for layer in LAYERS for part in PARTS
                    for k in anchors for rank in RANKS}
        actual = case["parts"]
        _check(expected and actual.keys() == expected,
               f"GDN coverage {name}: missing={len(expected - actual.keys())}, extra={len(actual.keys() - expected)}")
        _check(all(_digest(d) for d in actual.values()), "invalid core digest " + name)
        if "_core_events" in case:
            _events(case, spans, name)

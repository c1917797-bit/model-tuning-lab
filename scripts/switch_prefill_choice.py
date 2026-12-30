"""Choose among observed tiny CPU prefill schedules. Calls are not a latency estimate."""

from switch_prefill_probe import LIMIT
from switch_trial import require
from switch_tuning import _finite


_BATCHES = (1, 5, 8, 16)
_CACHE = {"0.conv", "0.recurrent", "1.key", "1.value", "2.conv", "2.recurrent"}


def _step(step, batch, prefix, width):
    require(
        type(step) is dict
        and type(step.get("prefix")) is int
        and step["prefix"] == prefix
        and type(step.get("width")) is int
        and step["width"] == width,
        "inconsistent prefix or width",
    )
    shapes = step.get("layer_inputs")
    layers, cache = step.get("layer_max_abs"), step.get("cache_max_abs")
    require(
        shapes == [[batch, width, 32]] * 3
        and all(type(n) is int for shape in shapes for n in shape)
        and type(layers) is list
        and len(layers) == 3
        and type(cache) is dict
        and cache.keys() == _CACHE,
        "incomplete decoder shape or state evidence",
    )
    changes = step.get("top1_changes")
    errors = [*layers, *cache.values(), step.get("max_logit_delta")]
    require(
        type(changes) is int
        and 0 <= changes <= batch * width
        and all(_finite(e) and e >= 0 for e in errors),
        "invalid prefix error or top1 count",
    )
    aligned = changes == 0 and max(errors) <= LIMIT
    require(step.get("aligned") is aligned, "inconsistent prefix alignment")
    return aligned


def _checked(row):
    require(type(row) is dict, "missing prefill observation")
    batch, cuts, steps = row.get("batch"), row.get("cuts"), row.get("steps")
    require(
        type(batch) is int
        and batch in _BATCHES
        and type(cuts) is list
        and cuts
        and all(type(n) is int and n > 0 for n in cuts)
        and type(steps) is list
        and len(steps) == len(cuts),
        "invalid batch, cuts or missing steps",
    )
    prefix, first = 0, None
    for width, step in zip(cuts, steps):
        prefix += width
        if not _step(step, batch, prefix, width) and first is None:
            first = prefix
    require(
        row.get("aligned") is (first is None)
        and "first_bad_prefix" in row
        and type(row["first_bad_prefix"]) is type(first)
        and row["first_bad_prefix"] == first
        and type(row.get("top1_changes")) is int
        and row["top1_changes"] == sum(s["top1_changes"] for s in steps)
        and _finite(row.get("max_logit_delta"))
        and row["max_logit_delta"] == max(s["max_logit_delta"] for s in steps),
        "inconsistent prefill summary",
    )
    return batch, tuple(cuts)


def _best(rows, batch, limit):
    require(type(rows) is list, "expected prefill observations")
    seen, candidates = set(), []
    for row in rows:
        key = _checked(row)
        require(key not in seen, "duplicate prefill observation")
        seen.add(key)
        size, cuts = key
        if (
            size == batch
            and row["aligned"]
            and sum(cuts) == 17
            and cuts[-1] == 1
            and max(cuts) <= limit
        ):
            candidates.append(cuts)
    if candidates:
        return list(min(candidates, key=lambda cuts: (len(cuts), cuts)))
    return None


def choose(native, patched, *, batch, limit):
    """Compare complete observed routes only. Never splice prefixes or extrapolate widths."""
    require(type(batch) is int and batch in _BATCHES, "invalid prefill batch")
    require(type(limit) is int and limit > 0, "invalid per-request chunk limit")
    original = _best(native, batch, limit)
    alternative = _best(patched, batch, limit)
    if alternative and (not original or len(alternative) < len(original)):
        action, cuts = "review_patch", alternative
    elif original:
        action, cuts = "reuse_native", original
    else:
        action, cuts = "review_gap", None
    return dict(
        action=action,
        cuts=cuts,
        calls=len(cuts) if cuts else None,
        native_alternative=original,
        performance_evidence=False,
        deployment_permitted=False,
        device_requested=False,
    )

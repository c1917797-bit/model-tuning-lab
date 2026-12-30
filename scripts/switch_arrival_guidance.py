"""One offline decision from an independently checked arrival capture."""

from switch_trial import digest, require, script_id

PIN = "arrival_guidance_sha256"
SCORE = "arrival_design_score"
# Exploration tolerance in the acquisition objective, never a latency or quality allowance.
RETAIN = 0.99


def entries(inputs, count, case, policy):
    if inputs is None:
        return {}
    require(type(inputs) in (tuple, list), "need ordered arrival captures")
    indexed = {}
    last = -1
    for doc in inputs:
        keys = {"step", "root", "instrumented"}
        require(
            type(doc) is dict
            and doc.keys() in (keys, keys | {"site", "model_source"})
            and ("site" not in doc or doc["site"] is not None and doc["model_source"] is not None)
            and type(doc["step"]) is int
            and last < doc["step"] < count
            and "arrival_steps" in case
            and policy["scope"] == "offline",
            "need fresh offline profiling of an ordered, completed arrival step",
        )
        last = doc["step"]
        indexed[last] = doc
    return indexed


def verify(case, policy, request, receipt, row, seen, past, source):
    from switch_arrival_path import diagnose

    report = diagnose(case, policy, request, receipt, row, seen, source)
    require(
        past.isdisjoint((report["profile_identity"], report["profile_sha256"])),
        "arrival diagnosis already included in prior",
    )
    handoff = report.get("site_review", {}).get("handoff", {})
    shift = handoff.get("repeated_shift", False)
    axes = handoff["inspect_axes"] if shift else report["change"]["review_axes"]
    return dict(
        schema="switch-arrival-guidance/v1",
        code_sha256=script_id("switch_arrival_guidance.py"),
        diagnosis_sha256=digest(report),
        step=request["step"],
        candidate=request["candidate"],
        screen_sha256=report["screen_sha256"],
        profile_sha256=report["profile_sha256"],
        source_sha256=digest(source["site"]) if "site" in source else None,
        synthetic=report["synthetic"],
        family=report["change"]["after"],
        cache_alignment=report["cache_alignment"],
        repeated_shift=shift,
        axes=axes,
        service_training=False,
        speedup_proven=False,
    )


def changes(previous, settings):
    return sorted(
        k for k in previous.keys() | settings.keys() if previous.get(k) != settings.get(k)
    )


def isolated(previous, settings, axes):
    delta = changes(previous, settings)
    return len(delta) == 1 and delta[0] in axes


def prioritize(ranked, prior, focus, method, metric, remaining, budget, cold):
    """Compare with the profiled arm, leaving the scheduled control and GP outputs intact."""
    best = ranked[0]
    axes = focus["axes"]
    candidates = [r for r in ranked if isolated(prior, r["settings"], axes)]

    def permits_next(row):
        return budget is None or any(x is not row and budget.fits(row, x) for x in ranked)

    eligible = candidates
    if remaining >= 2 and budget and permits_next(best):
        eligible = [r for r in candidates if permits_next(r)]
    selected = best
    summary = dict(
        focus,
        original=best["candidate"],
        isolated=len(candidates),
        eligible=len(eligible),
        considered=len(ranked),
    )
    if not axes:
        status = focus.get("cache_alignment", {}).get("reason") or "inconclusive"
    elif not candidates:
        status = "no_isolated_candidate"
    elif not eligible:
        status = "preserve_affordable_successor"
    elif method == "profile_seed":
        if cold(best)[0]:
            status = "preserve_reviewed_prior"
        elif cold(eligible[0])[:2] < cold(best)[:2]:
            status = "preserve_prior_bound"
        else:
            selected = eligible[0]
            status = "aligned" if selected is best else "prioritized"
    elif metric == "continuation_value":
        status = "preserve_continuation"
    elif best[metric] <= 0:
        status = "no_positive_score"
    elif eligible[0][metric] < RETAIN * best[metric]:
        status = "outside_tolerance"
    else:
        selected = eligible[0]
        status = "aligned" if selected is best else "prioritized"

    # Preserve the raw quote for costs, stopping, future calibration and forecast replay.
    # This separate utility also lets the numerical audit check the same exploration rule.
    ordered = [selected] + [r for r in ranked if r is not selected]
    if metric and metric != "continuation_value":
        bonus = {r["candidate"] for r in eligible}
        ordered = [
            dict(
                r,
                arrival_design_score=r[metric]
                * (1 if r["candidate"] in bonus or not bonus or best[metric] <= 0 else RETAIN),
            )
            for r in ordered
        ]
        summary.update(
            metric=metric,
            minimum_fraction=RETAIN,
            original_score=best[metric],
            selected_score=selected[metric],
            relative_loss=(1 - selected[metric] / best[metric] if best[metric] > 0 else None),
        )
    summary.update(
        status=status,
        selected=selected["candidate"],
        original_rank=ranked.index(selected) + 1,
        changes_from_profiled=changes(prior, selected["settings"]),
    )
    return ordered, summary

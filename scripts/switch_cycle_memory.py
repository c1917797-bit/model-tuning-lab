"""Cross-checkpoint CPU priors. Keep model families, timing paths and hardware apart."""

import json
import math
from statistics import median

import switch_auto_tune as tune
from switch_trial import digest, require
from switch_tuning import bound_sha


def identity(ctx, jobs):
    # A model name or tensor index alone cannot distinguish checkpoint revisions.
    case = jobs["cases"]["new"]
    model, pin = case["model"], case["checkpoint"]
    experiment = {k: v for k, v in ctx.items() if k != "job_sha256"}
    layout = {
        key: model.get(key)
        for key in (
            "architecture",
            "structure",
            "layer_types",
            "dtype",
            "parameter_count",
            "vocab_size",
        )
    }
    require(pin and bound_sha(pin["weights_sha256"]), "need verified target weights")
    return digest([experiment, layout, pin["tokenizer_bundle_sha256"]]), pin["weights_sha256"]


def discover(app, base, ctx, jobs, history):
    """Reuse only finished, independently replayable CPU comparisons in this private workspace."""
    from switch_auto_review import _decision, VETO

    family, target = identity(ctx, jobs)
    if history and history[-1]["record"]["session"] == app._session(history):
        return history[-1]["record"]["transfer"]
    sources = []
    for path in sorted(base.iterdir()):
        if not bound_sha(path.name) or path.name == digest(ctx):
            continue
        require(not path.is_symlink() and path.is_dir(), "linked experiment")
        first = path / "00000000.json"
        if not first.is_file():
            continue
        require(not first.is_symlink(), "linked history")
        seed = json.loads(first.read_bytes(), object_pairs_hook=app.checkpoint._unique)["record"]
        other = seed["context"]
        if (
            not other.get("cycle")
            or other["scripts"] != ctx["scripts"]
            or not seed["jobs"]["cases"]["new"]["checkpoint"]
        ):
            continue
        signature, weights = identity(other, seed["jobs"])
        if signature != family or weights == target:
            continue
        require(digest(other) == path.name, "wrong CPU context directory")
        records = app._records(path, other)
        for i, item in enumerate(records):
            row = item["record"]
            require(_decision(row, records[:i]) == row["action"], "unreplayable transfer source")
        if any(s["record"]["action"] in VETO for s in records):
            continue
        for item in records:
            row = item["record"]
            if row["action"] not in ("retain_native", "cpu_candidate_only") or other["short"]:
                continue
            if other["business"] and not row["business"]["consistent_speedup"]:
                continue
            sources.append(
                dict(
                    weights_sha256=weights,
                    receipt_sha256=item["sha256"],
                    entry=row["tuning"]["history_entry"],
                    family_sha256=family,
                )
            )
    return dict(family_sha256=family, target_sha256=target, sources=sources)


def observations(ctx, jobs, book):
    family, target = identity(ctx, jobs)
    require(
        family == book["family_sha256"] and target == book["target_sha256"],
        "different transfer family",
    )
    unique, seen, by_model = set(), set(), {}
    for src in book["sources"]:
        weights, pin = src["weights_sha256"], src["receipt_sha256"]
        entry = src["entry"]
        require(
            bound_sha(weights)
            and weights != target
            and bound_sha(pin)
            and pin not in unique
            and src["family_sha256"] == family
            and bound_sha(entry["context_sha256"])
            and entry["context_sha256"] != digest(ctx)
            and entry["short"] is False,
            "aliased or invalid CPU transfer source",
        )
        unique.add(pin)
        rows, blocked = tune._history(
            [entry], ctx["threads"], entry["context_sha256"], ctx["large"]
        )
        require(not blocked, "failed source cannot supply positive labels")
        for r in rows:
            if r["trial_sha256"] in seen:
                continue
            seen.add(r["trial_sha256"])
            key = weights, digest(r["config"])
            by_model.setdefault(key, []).append(r)
    # Repeated measurements from one source do not get multiple model votes.
    return [
        dict(
            weights_sha256=key[0],
            config=samples[0]["config"],
            gain=median(x["gain"] for x in samples),
            dispersion=max(x["dispersion"] for x in samples),
            share=median(x["profiles"]["native"]["shares"].get("lm_head", 0.0) for x in samples),
        )
        for key, samples in sorted(by_model.items())
    ]


def adjust(scores, neighbors, current, previous):
    """Use a prior for exploration only. Negative or conflicting transfer never promotes an arm."""
    for score in scores:
        cfg = score["config"]
        samples = [r for r in neighbors if r["config"] == cfg]
        if not samples or any(r["config"] == cfg for r in previous):
            continue
        x = current[0]["profiles"]["native"]["shares"].get("lm_head", 0.0)
        sigma = max([0.05] + [s["dispersion"] for s in samples])
        fit = tune.transfer(
            [([1.0, s["share"]], s["gain"]) for s in samples], [1.0, x], [], sigma, 0.0
        )
        # Shrink an out-of-family signal after the first actual target probe.
        reference = [r["gain"] for r in neighbors if r["config"] == current[0]["config"]]
        error = abs(median(reference) - current[0]["gain"]) if reference else 1.0
        weight = min(0.25, len(samples) / (len(samples) + 4)) / (1 + error / sigma)
        signal = math.tanh(fit["prior"] / (fit["sd"] + sigma))
        score["cross_model"] = dict(
            sources=len(samples),
            prior=fit["prior"],
            sd=fit["sd"],
            weight=weight,
            adjusted=score["two"] * (1 + weight * signal),
        )
    return sorted(
        scores,
        key=lambda r: (r.get("cross_model", {}).get("adjusted", r["two"]), r["prior"], r["one"]),
        reverse=True,
    )


def calibrate(neighbors, row):
    samples = [r for r in neighbors if r["config"] == row["config"]]
    if not samples:
        return None
    share = row["profiles"]["native"]["shares"].get("lm_head", 0.0)
    sigma = max([0.05, row["dispersion"]] + [s["dispersion"] for s in samples])
    result = tune.transfer(
        [([1.0, s["share"]], s["gain"]) for s in samples], [1.0, share], [row["gain"]], sigma, 0.0
    )
    return dict(
        result,
        sources=len(samples),
        error=abs(result["prior"] - row["gain"]),
        sign_conflict=result["prior"] * row["gain"] < 0,
    )

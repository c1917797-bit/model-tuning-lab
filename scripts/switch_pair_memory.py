"""Local CPU outcomes only. Recompute the whole applicable history before the next choice."""

from pathlib import Path
import json
import statistics

from switch_planner import transfer
from switch_trial import digest, require

VETO = {"timing_binding_failure", "timed_output_failure"}


def _effect(measured):
    # One observation per independent run. Use the worst total-work improvement
    # across lengths. Warmup and the old model cannot improve this estimate.
    groups = []
    deviations = []
    for sample in measured["prompts"]:
        changes = []
        totals = dict(new_native=0, new_last=0)
        for triplet in sample["rounds"][1:]:
            spans = {r["arm"]: r["stamps_ns"][-1] - r["stamps_ns"][0] for r in triplet}
            changes.append(1 - spans["new_last"] / spans["new_native"])
            for name in totals:
                totals[name] += spans[name]
        groups.append(1 - totals["new_last"] / totals["new_native"])
        deviations.append(statistics.stdev(changes))
    return dict(gain=min(groups), dispersion=max(deviations))


def decide(facts, measured, history, prompts):
    """CPU gain is only eligible after checking independent uncached answers."""
    result = dict(
        selected="new_native",
        observed=None,
        previous_runs=len(history),
        service_training=False,
        performance_evidence=False,
        deployment_permitted=False,
    )
    if facts["action"] != "measure":
        require(measured is None, "timing after a failed gate")
        return dict(result, action=facts["action"], selected=None)
    if any(d["action"] in VETO for d in history):
        require(measured is None, "timing after an unresolved accuracy failure")
        return dict(result, action="review_previous_failure", selected=None)
    import switch_pair_timing as timing

    review = timing.review(measured)
    result["timing"] = review
    for arm, expected in facts.get("model_specs", {}).items():
        require(measured["models"][arm] == expected, "different timed CPU model")
    if not timing.verify_bindings(measured, prompts, facts["weights"], facts["quality"]["answers"]):
        return dict(result, selected=None, action="timing_binding_failure")
    if not review["passed"]:
        return dict(result, selected=None, action="timed_output_failure")
    result["observed"] = _effect(measured)
    previous = [d["observed"] for d in history if d["observed"] is not None]
    observations = [*previous, result["observed"]]
    # Do not let one unusually quiet repeat collapse the credible interval.
    # Treat a run as one noisy observation, not one observation per token.
    noise = max(0.01, max(r["dispersion"] for r in observations))
    fit = transfer([], [1.0], [r["gain"] for r in observations], noise, 0)
    result.update(
        calibration=dict(fit, noise=noise, independent_runs=len(observations)),
        previous_rejections=sum(d["action"] == "retain_native" for d in history),
    )
    if review["selected"] != "new_last":
        return dict(result, action="retain_native")
    if (
        not history
        or history[-1].get("timing", {}).get("selected") != "new_last"
        or history[-1]["observed"] is None
        or fit["net_lower"] <= 0
    ):
        return dict(result, action="need_independent_confirmation")
    return dict(result, action="cpu_candidate_only", selected="new_last")


def ledger(folder, facts, prompts, acquire, *, replay=None):
    """Content-address each result. A replay verifies fresh model checks and never takes timings."""
    key = digest(facts["context"])
    root = Path(folder) / key
    if replay is None:
        root.mkdir(parents=True, exist_ok=True)
    require(root.is_dir() and not root.is_symlink(), "no matching private CPU history")
    previous = None
    history = []
    seen = set()
    files = sorted(root.iterdir())

    def record(raw):
        if raw is not None:
            for sample in raw["prompts"]:
                for triplet in sample["rounds"]:
                    for row in triplet:
                        fingerprint = digest(row["stamps_ns"])
                        require(fingerprint not in seen, "duplicated CPU clocks")
                        seen.add(fingerprint)
        decision = decide(facts, raw, history, prompts)
        return dict(
            schema="switch-pair-experiment/v1",
            sequence=len(history),
            previous=previous,
            facts=facts,
            measured=raw,
            decision=decision,
        )

    for i, path in enumerate(files):
        require(
            path.name == f"{i:08d}.json" and path.is_file() and not path.is_symlink(),
            "unexpected CPU ledger entry or missing prefix",
        )
        stored = json.loads(path.read_text(encoding="utf-8"))
        entry = record(stored["record"]["measured"])
        pin = digest(entry)
        require(
            digest(stored) == digest(dict(sha256=pin, record=entry)),
            "different CPU inputs, measurement, decision or prefix",
        )
        if replay == pin:
            return stored
        previous = pin
        history.append(entry["decision"])
    require(replay is None, "unknown replay digest for current inputs")
    permitted = facts["action"] == "measure" and not any(d["action"] in VETO for d in history)
    measured = acquire() if permitted else None
    entry = record(measured)
    stored = dict(sha256=digest(entry), record=entry)
    path = root / f"{len(history):08d}.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(stored, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")
    return stored

"""Join locally declared msprof events to one verified mixed-arrival activation."""

import switch_arrival_steps as steps
import switch_profile
import switch_rewrite_clock as clock
import switch_rewrite_export as exporter
from switch_trial import require


def align(batch, files, clocks, root, *, synthetic, metadata=None):
    """Return sanitized device nodes in the arm's common nanosecond clock.

    The caller first validates the stream and steps, then binds the file and
    clock declarations to this activation. A file-local device ID is resolved
    only by the explicit exporter manifest. No time-based rank matching.
    """
    trace = batch["arrival_steps"]
    require(
        trace["schema"] == steps.SCHEMA and trace["trace_sha256"] == steps.seal(batch),
        "stale arrival trace",
    )
    ranks = trace["ranks"]
    require(
        type(synthetic) is bool and type(clocks) is list and len(clocks) == len(ranks),
        "missing rank clocks or invalid scope",
    )
    raw = exporter.load(root, files, capture_id=batch["sample_id"])
    require(
        raw["synthetic"] is synthetic and len(raw["timelines"]) == len(ranks),
        "different profile scope or rank count",
    )
    require(
        raw["idle_ranks"] == [r for r, worker in enumerate(ranks) if not worker["steps"]],
        "idle rank disagrees with arrival schedule",
    )
    # All classes use the same origin. The earliest arrival can be later
    # than zero and the last request by arrival need not finish last.
    end = max(
        round((row["arrival_ms"] + row["end_ms"]) * 1e6)
        for group in batch["requests"]
        for row in group
    )
    devices = []
    for r, worker in enumerate(ranks):
        require(type(worker["rank"]) is int and worker["rank"] == r, "physical rank drift")
        schedule = worker["steps"]
        (audit,) = clock.audit_groups([(schedule, (0, end))], raw["timelines"][r], clocks[r])
        require(all(audit["events"]), "active arrival step without a device task")
        # Match the fixed-batch host DAG's conservative, per-rank error.
        # Prove this symmetric bound fits even when the exact clock
        # envelope for the particular event is narrower or asymmetric.
        error = audit["max_endpoint_error_ns"]
        for step, events in enumerate(audit["events"]):
            window = schedule[step]
            for idx, (a, b, family, _) in zip(audit["indices"][step], events):
                require(
                    window["start_ns"] <= a - error and b + error <= window["end_ns"],
                    "uncertain event outside rank step",
                )
                if metadata is not None:
                    metadata[f"d{r}_{idx}"] = raw["metadata"][r][idx]
                devices.append(
                    dict(
                        id=f"d{r}_{idx}",
                        rank=r,
                        step=step,
                        kind=switch_profile.KINDS.get(family, "unknown"),
                        label=raw["metadata"][r][idx]["canonical_label"],
                        start_ns=a,
                        end_ns=b,
                        error_ns=error,
                    )
                )
    return devices

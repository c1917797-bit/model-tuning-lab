"""Decompose archived mean TTFT changes by submit ordinal, never by elapsed window."""

import json
import math

import switch_apc_history as apc


def _panel(pairs):
    """All pairs contain 40 requests per arm. Their submit spans can overlap."""
    groups = []
    tolerance = 0.0
    for pair in pairs:
        for arm in apc.ARMS:
            row = pair[arm]
            avg = math.fsum(c["count"] * c["mean_ttft_ms"] for c in row["cohorts"]) / 40
            # Use the same decimal/ULP tolerance as the pinned source audit.
            apc._close(row["mean_ttft_ms"], avg)
            tolerance += max(1e-10, 8 * math.ulp(avg)) / len(pairs)
    for i, size in enumerate((16, 16, 8)):
        delta = math.fsum(
            p["candidate"]["cohorts"][i]["mean_ttft_ms"] - p["native"]["cohorts"][i]["mean_ttft_ms"]
            for p in pairs
        ) / len(pairs)
        groups.append(
            dict(
                ordinals=pairs[0]["native"]["cohorts"][i]["ordinals"],
                count=size * len(pairs),
                mean_delta_ms=delta,
                contribution_ms=delta * size / 40,
            )
        )
    total = math.fsum(
        p["candidate"]["mean_ttft_ms"] - p["native"]["mean_ttft_ms"] for p in pairs
    ) / len(pairs)
    first, middle, last = (c["contribution_ms"] for c in groups)
    residual = math.fsum((first, middle, last, -total))
    if abs(residual) > tolerance:
        raise ValueError("archived TTFT contributions do not close")
    later = middle + last
    status, fraction = "no_first16_saving", None
    if first < -tolerance:
        fraction = later / -first if later > tolerance else 0.0
        if later <= tolerance:
            status = "none"
        elif total < -tolerance:
            status = "partial"
        elif total > tolerance:
            status = "reversed"
        else:
            status = "full"
    return dict(
        cohorts=groups,
        overall_delta_ms=total,
        later24_contribution_ms=later,
        offset_status=status,
        offset_fraction=fraction,
        closure_error_ms=residual,
        closure_tolerance_ms=tolerance,
    )


def audit(root=apc.ROOT):
    """Use only the vetted C16 fixed-output summaries from the local object store."""
    src = apc.audit(root)
    pairs = src["pairs"]
    return dict(
        schema="switch-arrival-history/v1",
        status="needs_request_clocks",
        needs_request_clocks=True,
        commit=src["commit"],
        arrival_sha256=src["arrival_sha256"],
        audit_sha256=src["audit_sha256"],
        manifest_sha256=src["manifest_sha256"],
        model=src["model"],
        workload=src["workload"],
        grouping="submit_ordinals_per_pair_zero_based_inclusive",
        sign="candidate_minus_native_ms",
        pairs=[dict(pair=p["pair"], **_panel([p])) for p in pairs],
        all_pairs=_panel(pairs),
        historical_summary_only=True,
        per_request_verified=False,
        p95_recomputed=False,
        queue_inferred=False,
        causal_attribution=False,
        admission_granted=False,
        quality_deferred=True,
        performance_evidence=False,
        service_training=False,
        query_rewrite_measured=False,
        deployment_permitted=False,
        device_requested=False,
    )


if __name__ == "__main__":
    try:
        print(json.dumps(audit(), sort_keys=True, allow_nan=False, indent=2))
    except apc.HistoryUnavailable as exc:
        raise SystemExit(str(exc)) from None
    except (OSError, ValueError):
        raise SystemExit("Cannot verify archived TTFT cohorts offline.") from None

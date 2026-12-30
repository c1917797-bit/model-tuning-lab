"""Shadow audit of additional transfer attempts in a verified, fixed paid prefix."""

from collections import Counter
from datetime import date
from fractions import Fraction

import switch_memory as memory
from switch_trial import digest, require
from switch_tuning import bound_sha

MIN_STATES = 3
MIN_DAYS = 2


def score(observations):
    """Compare exact card ticks, removing every alias of a state together."""
    seen, days = set(), set()
    paid, losses = Counter(), Counter()
    for row in observations:
        key, day = row.get("id"), row.get("date")
        state = row.get("checkpoint_sha256")
        ns, bad = row.get("card_ns"), row.get("unsafe_or_unprofitable")
        require(
            type(key) is str
            and key
            and key not in seen
            and type(day) is str
            and date.fromisoformat(day).isoformat() == day
            and bound_sha(state)
            and type(ns) is int
            and ns > 0
            and type(bad) is bool,
            "invalid or repeated historical risk observation",
        )
        seen.add(key)
        days.add(day)
        paid[state] += ns
        if bad:
            losses[state] += ns
    total, failed = sum(paid.values()), sum(losses.values())
    floor = min(
        (Fraction(failed - losses[k], total - paid[k]) for k in paid if paid[k] < total),
        default=None,
    )
    if len(paid) < MIN_STATES or len(days) < MIN_DAYS:
        status = "insufficient_history"
    elif 2 * failed <= total:
        status = "below_threshold"
    elif 2 * floor <= 1:
        status = "concentrated"
    else:
        status = "high_risk"
    return dict(
        status=status,
        prior_ids=sorted(seen),
        checkpoints=len(paid),
        days=len(days),
        card_ns=total,
        negative_card_ns=failed,
        cost_share=failed / total if total else None,
        min_leave_one_out_share=float(floor) if floor is not None else None,
        min_leave_one_out_ratio=[floor.numerator, floor.denominator] if floor is not None else None,
    )


def _proposal(trial, archive):
    """Freeze the risk stratum from the query and the original forecast, never its outcome."""
    record = archive[trial["id"]]["record"]
    p, env = record["protocol"], record["environment"]
    sources = []
    state = p.get("weights_sha256")
    if not bound_sha(state):
        return None
    for key in trial["candidate_ids"]:
        pin = archive[key]["record"]["protocol"].get("weights_sha256")
        if not bound_sha(pin) or pin == state:
            return None
        # A second receipt for the same weights can change the fitted prior.
        # Preserve its identity and role regardless of the iteration order.
        sources.append((pin, archive[key]["sha256"], trial["held_sources"].get(key, "fit")))
    # Compare like-for-like transfer attempts. A changed runtime needs its
    # own cost history even if cross-runtime borrowing was allowed for gain.
    cohort = digest(
        dict(
            environment={k: env[k] for k in ("architecture", "framework", "dtype", "structure")},
            protocol={
                k: p.get(k)
                for k in (
                    "name",
                    "scope",
                    "output_mode",
                    "hardware",
                    "workloads",
                    "traffic",
                    "references",
                    "limits",
                    "repetitions",
                    "baseline_goals",
                    "control",
                    "treatment",
                    "pipeline",
                    "chunked_prefill",
                    "dominant",
                    "implementation_sha256",
                    "runtime_sha256",
                    "tokenizer_bundle_sha256",
                )
            },
            sources=sorted(sources),
        )
    )
    return digest(["weights_sha256", state]), cohort


def _assess(proposal, day, prior, archive, reviews):
    if proposal is None:
        return dict(score([]), status="unverified_identity", cohort_sha256=None)
    state, cohort = proposal
    eligible = []
    for old in prior.get(cohort, ()):
        if old["checkpoint_sha256"] == state:
            continue
        identity = old["id"]
        review = reviews[identity]
        if (
            memory.known_before(archive[identity], day)
            and review["reviewed_on"] < day <= review["review_by"]
        ):
            eligible.append(old)
    return dict(score(eligible), cohort_sha256=cohort)


def _decisions(added, archive, reviews, charged, *, mask_dependencies=None):
    """Mask declined outcomes only in the sensitivity replay. Never refund a lease."""
    prior, result, masked = {}, {}, set()
    targets = {t["id"]: t for t in added}
    sequence = targets if mask_dependencies is None else mask_dependencies
    for key in sequence:
        if mask_dependencies is not None:
            missing = masked.intersection(mask_dependencies[key])
            if missing:
                # Even a veto or a shared attempt can depend on a declined
                # experiment. Its original forecast can no longer be assumed.
                return result, dict(target=key, missing_sources=sorted(missing)), prior
        if key not in targets:
            continue
        row = targets[key]
        day = row["date"]
        proposal = _proposal(row, archive)
        result[key] = _assess(proposal, day, prior, archive, reviews)
        if proposal is None:
            continue
        state, cohort = proposal
        if mask_dependencies is not None and result[key]["status"] == "high_risk":
            masked.add(key)
            continue
        # Bind the actual target only after this decision has been made.
        require(
            row["cost"]["review_sha256"] == digest(reviews[key])
            and reviews[key]["state"] == "adopted",
            "unverified cost review",
        )
        prior.setdefault(cohort, []).append(
            dict(
                id=key,
                date=day,
                checkpoint_sha256=state,
                card_ns=charged[key],
                unsafe_or_unprofitable=row["unsafe_or_unprofitable"],
            )
        )
    return result, None, prior


def _policy(rows, withheld, charged):
    attempts = [t for t in rows if t["id"] not in withheld]
    stopped = [t for t in rows if t["id"] in withheld]
    missed = {t["id"]: t["gain"] for t in stopped if not t["unsafe_or_unprofitable"]}
    require(all(v is not None for v in missed.values()), "missing positive transfer label")
    negative = [t for t in attempts if t["unsafe_or_unprofitable"]]
    failures = [t for t in stopped if t["unsafe_or_unprofitable"]]

    def ticks(group):
        return sum(charged[t["id"]] for t in group)

    return dict(
        attempts=len(attempts),
        attempt_card_ns=ticks(attempts),
        negative_transfers=len(negative),
        negative_transfer_card_ns=ticks(negative),
        withheld=len(stopped),
        withheld_card_ns=ticks(stopped),
        withheld_negative=len(failures),
        withheld_negative_card_ns=ticks(failures),
        withheld_unmatched=sum(t["gain"] is None for t in stopped),
        missed_positive=len(missed),
        missed_gains=missed,
    )


def audit(added, archive, reviews, charged, dependencies, *, reforecast=None):
    """Score only the incremental decisions. Never promote a rule to the live planner."""
    labels, _, _ = _decisions(added, archive, reviews, charged)
    high = {key for key, row in labels.items() if row["status"] == "high_risk"}
    masked, conflict, prior = _decisions(
        added, archive, reviews, charged, mask_dependencies=dependencies
    )
    skipped = {key for key, row in masked.items() if row["status"] == "high_risk"}
    step = reforecast(conflict) if conflict and reforecast else None
    if step and step["alternative"] and step["alternative"]["added"]:
        # A newly suggested transfer still faces the risk rule. Never append
        # the logged target result to this hypothetical decision path.
        key = conflict["target"]
        query = dict(id=key, **step["alternative"])
        step["alternative_risk"] = _assess(
            _proposal(query, archive), archive[key]["date"], prior, archive, reviews
        )
    return dict(
        schema="switch-added-risk/v1",
        scope="Added attempts on a fixed paid log. Withholding never refunds a lease.",
        minimum_checkpoints=MIN_STATES,
        minimum_days=MIN_DAYS,
        threshold="Failures consume over half of card time even after dropping any one checkpoint",
        decisions=labels,
        status_counts=dict(Counter(row["status"] for row in labels.values())),
        policies=dict(
            follow=_policy(added, set(), charged),
            hold_high_risk=_policy(added, high, charged),
            abstain=_policy(added, set(labels), charged),
        ),
        feedback_sensitivity=dict(
            decisions=masked,
            changed_actions=sorted((high ^ skipped).intersection(masked)),
            first_dependency_conflict=conflict,
            reforecast=step,
            policy=None if conflict else _policy(added, skipped, charged),
        ),
        live_policy_changed=False,
        deployment_permitted=False,
    )

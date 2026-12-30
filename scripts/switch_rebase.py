"""Keep a bounded, offline no-repeat list across control changes, never old gain labels."""

from switch_trial import digest, require
from switch_tuning import positive, sha


def reviewable(row):
    """Only verified, calibrated rows may serve as a new comparison baseline."""
    fit = row.get("calibration", {})
    return (
        not row["hard_failures"]
        and row["screening_pass"] is True
        and fit.get("route") == "review_candidate"
        and positive(fit.get("net_lower"))
    )


def _seal(policy, rounds):
    return digest([{k: v for k, v in policy.items() if k != "screened_history"}, rounds])


def proof_ids(policy):
    """Keep opaque sample and rank proof hashes, not prompts, timings or gain labels."""
    rounds = policy.get("screened_history", {}).get("rounds", ())
    return {key for row in rounds for key in row["verified_ids"]}


def held(case, policy):
    """Scope to the emitted advisory, including the new profile, case, and remaining budget."""
    if "screened_history" not in policy:
        require(
            "screened_rounds_sha256" not in case,
            "offline advisory requires its matching next-policy and prior screens",
        )
        return {}
    saved = policy["screened_history"]
    require(isinstance(saved, dict) and set(saved) == {"rounds", "seal"}, "bad rebase history")
    rounds = saved["rounds"]
    require(
        policy["scope"] == "offline"
        and policy["case_sha256"] == digest(case)
        and isinstance(rounds, list)
        and 0 < len(rounds) < 64
        and case.get("screened_rounds_sha256") == digest([policy["budget"], rounds])
        and _seal(policy, rounds) == saved["seal"],
        "rebase history outside its offline advisory",
    )
    previous = None
    blocked, sources = {}, set()
    seen = set()
    count = policy["budget"]
    for row in rounds:
        ctrl = row["control"]
        keys = row["verified_ids"]
        require(
            keys
            and all(sha(k) for k in keys)
            and keys == sorted(set(keys))
            and seen.isdisjoint(keys),
            "reused sample or rank proof across controls",
        )
        seen.update(keys)
        require(
            sha(ctrl)
            and sha(row["policy_sha256"])
            and (previous is None or previous == ctrl)
            and row["trials"]
            and row["trials"][-1]["passed"] is True,
            "broken control chain",
        )
        blocked[ctrl] = "earlier control"
        for item in row["trials"]:
            key = item["candidate"]
            require(
                sha(key)
                and key not in blocked
                and type(item["passed"]) is bool
                and all(sha(item[k]) and item[k] not in sources for k in ("execution", "content")),
                "invalid or repeated rebase trial",
            )
            sources.update((item["execution"], item["content"]))
            blocked[key] = (
                "screened in earlier round" if item["passed"] else "failed earlier screen"
            )
            count += 1
        previous = row["trials"][-1]["candidate"]
    require(previous == digest(case["baseline"]) and count <= 64, "rebase target or budget drift")
    del blocked[previous]
    return blocked


def carry(case, policy, result, advisory):
    """Called after rank.plan has verified each receipt against its frozen request."""
    held(case, policy)
    requests, observations = result["requests"], result["observations"]
    require(
        len(requests) == len(observations) > 0
        and advisory["budget"] == policy["budget"] - len(observations),
        "rebase needs the complete verified prefix",
    )
    trials = []
    for req, row in zip(requests, observations):
        require(
            not row["hard_failures"]
            and req["policy_sha256"] == digest(policy)
            and digest(req["control"]) == digest(case["baseline"])
            and digest(req["treatment"]) == req["candidate"] == row["candidate"],
            "inconsistent rebase request",
        )
        trials.append(
            dict(
                candidate=row["candidate"],
                passed=row["screening_pass"],
                execution=row["evidence"],
                content=row["content_sha256"],
            )
        )
    require(reviewable(observations[-1]), "new control needs a positive net gain review")
    rounds = [
        *policy.get("screened_history", {}).get("rounds", []),
        dict(
            control=digest(case["baseline"]),
            policy_sha256=digest(policy),
            trials=trials,
            verified_ids=result["verified_ids"],
        ),
    ]
    return dict(rounds=rounds, seal=_seal(advisory, rounds))


def bind(case, policy, result, follow, advisory):
    """Commit to the spent trials before sealing the policy against the new case."""
    rounds = carry(case, policy, result, advisory)["rounds"]
    follow["screened_rounds_sha256"] = digest([advisory["budget"], rounds])
    advisory["case_sha256"] = digest(follow)
    advisory["screened_history"] = dict(rounds=rounds, seal=_seal(advisory, rounds))

"""Re-score the same three independent service arms against two controls.

The caller supplies the observation rebuilt from the four performance originals
and an independently pinned contract. Pins identify records, not the physical
service. This module never starts an engine or certifies service provenance.
"""

from datetime import date

import switch_rewrite_history as history
import switch_concurrent_gate as gate
import switch_rewrite_quality as quality
from switch_rewrite_metrics import CONTROL, CANDIDATE, INCUMBENT
from switch_rewrite_separation import fingerprint
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


ARMS = (*quality.ARMS, INCUMBENT)
CONTROLS = (CONTROL, INCUMBENT)


def _check(plan, observation):
    """Require the final observation, never the first comparison alone."""
    require(
        plan.get("scope") in ("fixture", "offline_engine")
        and observation.get("schema") == history.SCHEMA
        and observation.get("control") == INCUMBENT
        and observation.get("valid_outputs") is True
        and observation.get("review_code_sha256") == history._version()
        and type(observation.get("released_ns")) is int
        and observation["released_ns"] > 0
        and bound_sha(observation.get("clock_sha256"))
        and type(observation.get("receipts")) is list
        and len(observation["receipts"]) == 4,
        "need the final reconciled old_best chain",
    )
    gate.check_quality(plan, observation)
    pins = [observation[k] for k in ("account_sha256", "report_sha256", "task_sha256")]
    for key in ("receipts", "groups", "proofs"):
        require(type(observation.get(key)) is list and observation[key], "missing execution IDs")
        pins.extend(observation[key])
    require(
        all(map(bound_sha, pins)) and len(set(pins)) == len(pins),
        "reused or unbound performance evidence",
    )
    history._check_costs(observation)
    history._regressions(observation)
    same = (
        plan["arms"][INCUMBENT]["tokenizer_sha256"] == plan["arms"][CANDIDATE]["tokenizer_sha256"]
    )
    require(observation["same_tokenizer"] is same, "different tokenizer comparison")


def _prepare(plan, observation, spec, paths, sensitive_categories):
    _check(plan, observation)
    contract, refs, scorer = quality._prepare(plan, observation, spec, paths)
    labels = spec["datasets"]["business"]["gates"]["categories"]
    require(
        type(sensitive_categories) is list
        and sensitive_categories
        and all(type(k) is str and k in labels for k in sensitive_categories)
        and len(set(sensitive_categories)) == len(sensitive_categories),
        "need all declared sensitive business categories",
    )
    contract["schema"] = "switch-large-quality-plan/v1"
    contract["scripts"]["large_quality"] = script_id("switch_large_quality.py")
    contract["sensitive_categories"] = sensitive_categories
    contract["arms"][INCUMBENT] = dict(
        arm_sha256=digest(plan["arms"][INCUMBENT]),
        settings_sha256=plan["preflight"]["settings_sha256"][INCUMBENT],
        devices=plan["arms"][INCUMBENT]["devices"],
    )
    return contract, refs, scorer


def freeze(plan, observation, spec, paths, *, sensitive_categories=None):
    """Freeze the private three-arm variant before collecting any quality runs."""
    categories = ["sensitive"] if sensitive_categories is None else sensitive_categories
    return _prepare(plan, observation, spec, paths, categories)[0]


def _replay(plan, observation, evidence):
    quality._fields(evidence, "contract contract_sha256 paths execution")
    frozen, pin, raw = evidence["contract"], evidence["contract_sha256"], evidence["execution"]
    require(bound_sha(pin) and digest(frozen) == pin, "need the independent quality plan digest")
    contract, refs, scorer = _prepare(
        plan, observation, frozen["spec"], evidence["paths"], frozen["sensitive_categories"]
    )
    require(digest(contract) == pin, "different quality plan, scorer, profile or observation")
    quality._fields(raw, quality._HEAD)
    quality._fields(raw["arms"], " ".join(ARMS))
    day = raw["evaluated_on"]
    require(
        raw["contract_sha256"] == pin
        and type(day) is str
        and date.fromisoformat(day).isoformat() == day
        and day <= date.today().isoformat(),
        "quality date or execution pin mismatch",
    )
    claimed = set(observation["proofs"])
    claimed.update(map(fingerprint, observation["receipts"] + observation["groups"]))
    after = observation["released_ns"]
    arms, lengths = {}, {}
    for name in ARMS:
        # Compare actual input lengths across all runs with the same tokenizer.
        tokenizer = plan["arms"][name]["tokenizer_sha256"]
        arm = quality._runs(
            raw["arms"][name],
            name,
            contract,
            observation,
            after,
            claimed,
            scoring=(refs, scorer, lengths.setdefault(tokenizer, {})),
        )
        arms[name] = arm["datasets"]
        after = arm["end_ns"]
    return contract, arms


def _worst(statuses):
    return next(s for s in ("regression", "inconclusive", "within_limits") if s in statuses)


def _comparison(contract, arms, baseline, same_tokenizer, candidate=CANDIDATE):
    datasets = {}
    for ds in quality.DATASETS:
        scored = quality._compare(
            ds,
            contract["samples"][ds],
            contract["spec"]["datasets"][ds]["gates"],
            [arms[name][ds] for name in (baseline, candidate)],
        )
        # Do not publish private category names or the underlying question IDs.
        public = dict(verdict=scored["verdict"], overall=scored["overall"])
        for axis in ("categories", "difficulty"):
            if axis in scored:
                public[axis] = {digest(k): v for k, v in scored[axis].items()}
        datasets[ds] = public
    scored = _worst([d["verdict"] for d in datasets.values()])
    return dict(
        verdict=scored if same_tokenizer else "inconclusive",
        same_tokenizer=same_tokenizer,
        datasets=datasets,
    )


def assess(plan, observation, evidence=None):
    """Check original answers. Incomplete or altered supplied proofs fail closed."""
    result = dict(
        status="missing",
        passed=False,
        veto=False,
        comparisons={},
        service_evidence=False,
        deployment_permitted=False,
        quality_evidence=False,
        device_requested=False,
    )
    if evidence is None:
        return result
    require(type(plan) is dict and type(observation) is dict, "missing verified performance chain")
    contract, arms = _replay(plan, observation, evidence)
    panels = {
        name: _comparison(contract, arms, name, name == CONTROL or observation["same_tokenizer"])
        for name in CONTROLS
    }
    verdict = _worst([item["verdict"] for item in panels.values()])
    engine = plan["scope"] == "offline_engine"
    result.update(
        status=verdict if engine else "diagnostic_only",
        native_vs_old=_comparison(
            contract, arms, INCUMBENT, observation["same_tokenizer"], CONTROL
        ),
        passed=engine and verdict == "within_limits",
        veto=engine and verdict == "regression",
        comparisons=panels,
        contract_sha256=digest(contract),
        execution_sha256=digest(evidence["execution"]),
        sensitive_categories_sha256=[digest(k) for k in contract["sensitive_categories"]],
    )
    return result

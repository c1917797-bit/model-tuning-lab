"""Replay a reviewed historical same-model comparison before reusing its winner."""

from copy import deepcopy
from hashlib import sha256
import json

import switch_ascend_review as review
import switch_large_evidence as large
import switch_large_search as search
import switch_rewrite_history as history
import switch_rewrite_preflight as prep
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


NATIVE, TREATMENT = "new_native", "new_optimized"


def _read(path, expected_sha256):
    require(bound_sha(expected_sha256), "missing incumbent file pin")
    raw = review.dispatch.ranking._input(path).read_bytes()
    require(raw, "empty incumbent evidence")
    require(sha256(raw).hexdigest() == expected_sha256, "different incumbent evidence")
    data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=review.dataset._unique)
    require(
        type(data) is dict and data.keys() == {"plan", "evidence"},
        "need the original incumbent plan and evidence",
    )
    return data["plan"], data["evidence"]


def _winner(rows):
    """Require one strict throughput winner without losses on any primary metric."""
    require([r["batch"] for r in rows] == list(review.dataset.WIDTHS), "missing incumbent widths")
    winner = None
    for row in rows:
        require(
            row["same_tokenizer"]
            and all(s.startswith(("regression.", "pooled_regression.")) for s in row["reasons"]),
            "unstable or incomparable incumbent",
        )
        arms = row["arms"]
        native, candidate = [
            large.metrics._rates(arms[name]["runs"]) for name in (NATIVE, TREATMENT)
        ]
        if all(a < b for a, b in zip(native, candidate)):
            arm = TREATMENT
        elif all(a > b for a, b in zip(native, candidate)):
            arm = NATIVE
        else:
            raise ValueError("incumbent tie or disagreement between median and pooled throughput")
        require(winner in (None, arm), "incumbent winner differs across widths")
        winner = arm
        # Stable, identical stopped outputs are required by the original paired
        # replay. Compare token rates as well as request rates and every latency.
        direction = 1 if arm == TREATMENT else -1
        for key in history.metrics._METRICS:
            a, b = [arms[name]["median"][key] for name in (NATIVE, TREATMENT)]
            rate = key in history.metrics._RATES
            panel = row["pooled" if rate else "pooled_latency"][key]
            margin = panel["throughput_margin" if rate else "latency_margin"] if panel else None
            require(
                margin is not None
                and direction * margin >= 0
                and direction * (b - a if rate else a - b) >= 0,
                "incumbent metric trade-off",
            )
    return winner


def _replay(plan, doc):
    if "control_study" in plan["preflight"]["profiles"]["new"]:
        from switch_ascend_control_run import replay

        rows, observation = replay(plan, doc)
        return _winner(rows), observation
    receipts = doc["receipts"]
    require(
        doc["schema"] == large.SCHEMA
        and len(receipts) in (2, 4)
        and digest(doc["arms"]) == digest(plan["arms"])
        and digest(doc["profiles"]) == digest(plan["preflight"]["profiles"]),
        "need matching incumbent comparison originals",
    )
    large.verify_replicas(plan, doc)
    prior = dict(prior=receipts[0], prior_coverage=receipts[1]) if len(receipts) == 4 else {}
    report, obs = history.observe(plan, *receipts[-2:], accounting=doc["accounting"], **prior)
    require(report["valid_outputs"], "invalid incumbent outputs")
    # A previous cross-model comparison does not choose this model's settings.
    front = history.metrics.verify(plan, receipts[0]) if prior else report["primary"]
    require(front["control"] == NATIVE, "need same-model incumbent controls")
    return _winner(front["batches"]), obs


def _bind(plan, case, old, image, archive_sha256, hardware_sha256):
    review.screen_roles(case, old)
    pre = plan["preflight"]
    profiles = pre["profiles"]
    previous = profiles["new"]
    ref = case["checkpoints"]["source"]
    require(
        plan["scope"] == "offline_engine"
        and pre["engine_inputs_checked"] is True
        and plan["warmups"] == 1
        and plan["repeats"] == 3
        and plan["max_tokens"] == case.get("max_tokens", 512) == previous.get("max_tokens", 512)
        and digest(previous["checkpoints"]["target"]) == digest(ref)
        and digest(pre["manifests"]["target"]) == ref["manifest_sha256"]
        and digest(previous["model"]) == digest(old["model"])
        and digest(previous["hardware"]) == digest(old["hardware"]) == digest(case["hardware"])
        and bound_sha(hardware_sha256)
        and hardware_sha256 != digest(["unbound", case["hardware"]]),
        "different incumbent checkpoint, hardware, scope or protocol",
    )
    review.require_framework(image, case, old, previous)
    coordinated = previous.get("coordinated_dp", False)
    if review.target_mode(previous, image):
        _, treatment = prep._layout(profiles, TREATMENT)
        coordinated = treatment["dp"] > 1
        if coordinated:
            review.target_layout(treatment)
    if "coordinated_dp" in previous:
        from switch_ascend_control_cost import marked
        from switch_ascend_control_pick import check_mode

        require(coordinated is True and marked(plan), "need an independent replica comparison")
        check_mode(previous, coordinated)
    native = review._image(image, archive_sha256)
    devices = case["baseline"]["tp"] * case["baseline"]["dp"] * case["baseline"]["pp"]
    actual = set()
    for name in (NATIVE, TREATMENT):
        layout, cfg = prep._layout(profiles, name)
        chunk = layout.get("chunked_prefill", True)
        arm = plan["arms"][name]
        if previous["model"]["architecture"] == "qwen3_5":
            require(
                (cfg["dp"] > 1) is (coordinated and name == TREATMENT),
                "different incumbent replica mode",
            )
        runtime = (
            native
            if name == NATIVE
            else review.host.candidate_identity(image, archive_sha256, cfg, chunk)
        )
        require(
            arm["runtime_sha256"] == runtime
            and arm["hardware_sha256"] == hardware_sha256
            and arm["model_sha256"] == ref["weights_sha256"]
            and arm["tokenizer_sha256"] == ref["tokenizer_bundle_sha256"]
            and digest(arm.get("stop_contract"))
            == digest(pre["tokens"]["new"].get("stop_contract"))
            and arm["devices"] == devices == cfg["tp"] * cfg["dp"] * cfg["pp"]
            and cfg["prefix_cache"] == 0,
            "different incumbent runtime, hardware, model or tokenizer",
        )
        actual.add(
            digest(review.launch.engine_args(previous["model"]["name"], cfg, chunk, devices))
        )
        control = prep.settings(previous["baseline"], previous.get("chunked_prefill", True))
        require(
            (prep.settings(cfg, chunk) == control) == (name == NATIVE),
            "different incumbent control or unchanged treatment",
        )
    require(len(actual) == 2, "same effective incumbent engine arguments")


def _check_old(plan, old, cfg, chunk):
    """Apply the 27B dispatch exclusions and current limits before paid calibration."""
    if old["model"]["architecture"] != "qwen3_5":
        return
    require(
        all(cfg[k] == 0 and 0 in old["space"][k] for k in search.DISABLED)
        and "hypic_replay" not in old
        and old.get("max_tokens", plan["max_tokens"]) == plan["max_tokens"],
        "unsupported incumbent switch, workload or generation cap",
    )
    pre = plan["preflight"]
    tokens = pre["tokens"]["new"]
    # Keep the original baseline here. Replacing it first would bypass the
    # current allow_tp / allow_dp / allow_pp locks when adopting a winner.
    current = dict(old, chunked_prefill=chunk, max_tokens=plan["max_tokens"])
    search._fixed(current, tokens, pre["manifests"]["target"])
    # Older capacity-only reports do not certify any physical routing.
    historical = pre.get("profiles", {}).get("new")
    profile = dict(old, chunked_prefill=chunk)
    routed = (
        cfg["dp"] > 1
        and type(historical) is dict
        and prep.capacity.routed(historical, TREATMENT)
        and digest(cfg) == digest(prep._layout(pre["profiles"], TREATMENT)[1])
    )
    if routed:
        # _bind and _replay authenticated the source comparison and its physical routes.
        for key in ("coordinated_dp", "target_replicas", "control_study"):
            profile.pop(key, None)
            if key in historical:
                profile[key] = historical[key]
    checked = prep.capacity.inspect(plan, tokens, profile, cfg, arm=TREATMENT if routed else None)
    require(checked["feasible"], "infeasible incumbent: " + ", ".join(checked["reasons"]))


def select(path, *, expected_sha256, case, old, image, archive_sha256, hardware_sha256):
    """Return a proposed control for this exact historical pair, never a global best."""
    plan, doc = _read(path, expected_sha256)
    return _select(
        plan,
        doc,
        expected_sha256=expected_sha256,
        case=case,
        old=old,
        image=image,
        archive_sha256=archive_sha256,
        hardware_sha256=hardware_sha256,
    )


def _select(plan, doc, *, expected_sha256, case, old, image, archive_sha256, hardware_sha256):
    """Use one pinned _read result for both source selection and settlement."""
    try:
        _bind(plan, case, old, image, archive_sha256, hardware_sha256)
        name, obs = _replay(plan, doc)
        layout, cfg = prep._layout(plan["preflight"]["profiles"], name)
        chunk = layout.get("chunked_prefill", True)
        _check_old(plan, old, cfg, chunk)
        profile = deepcopy(old)
        profile.pop("coordinated_dp", None)
        if (
            name == TREATMENT
            and cfg["dp"] > 1
            and (layout.get("coordinated_dp") is True or layout.get("target_replicas") is True)
        ):
            # Recheck locks against the original native control even when
            # verifying an already selected profile with a replaced baseline.
            _check_old(plan, dict(old, baseline=layout["baseline"]), cfg, chunk)
            profile["coordinated_dp"] = True
        profile["baseline"] = cfg
        profile["chunked_prefill"] = chunk
        if profile["model"]["architecture"] == "qwen3_5" and plan["max_tokens"] != 512:
            profile["max_tokens"] = plan["max_tokens"]
        return dict(
            old=profile,
            selected_arm=name,
            source_observation_sha256=digest(obs),
            selection_script_sha256=script_id("switch_ascend_incumbent.py"),
            evidence_sha256=expected_sha256,
            scope="historical_pair_only",
            quality_evidence=False,
            device_requested=False,
            deployment_permitted=False,
        )
    except (AttributeError, KeyError, TypeError, IndexError) as exc:
        raise ValueError("incomplete incumbent evidence") from exc


def verify_incumbent(path, *, expected_sha256, old, **context):
    report = select(path, expected_sha256=expected_sha256, old=old, **context)
    chosen = report["old"]
    require(
        prep.settings(old["baseline"], old.get("chunked_prefill", True))
        == prep.settings(chosen["baseline"], chosen["chunked_prefill"])
        and review.coordinated_old(old, context["image"]) is chosen.get("coordinated_dp", False),
        "different incumbent configuration",
    )
    return expected_sha256

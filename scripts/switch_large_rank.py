"""Replay a reviewed model transition and its local offline screening prefix.

The transition is supplied by the caller after switch_transition.assess. A
standalone trace may seed a diagnostic recommendation, never a service claim.
"""

from copy import deepcopy
import hashlib
import os
from pathlib import Path
import stat

import switch_joint as joint
import switch_joint_rank
from switch_joint_contract import activation_settings
import switch_large_search
import switch_reprofile
import switch_space
import switch_traffic
import switch_weight_files
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


def _local(path):
    p = Path(path)
    require(
        not str(path).replace("\\", "/").startswith("//")
        and "://" not in str(path)
        and (not p.drive or p.is_absolute()),
        "local path required",
    )
    return Path(os.path.abspath(p))


def _ordinary(p):
    info = p.lstat()
    require(
        (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode))
        and switch_weight_files._plain(info),
        "local inputs cannot contain links",
    )
    return stat.S_ISDIR(info.st_mode)


def _input(path, *, folder=False):
    p = _local(path)
    for ancestor in reversed(p.parents):
        _ordinary(ancestor)
    require(_ordinary(p) is folder, "wrong local input kind")
    if folder:
        # The profile reader walks the entire directory. Reject junctions
        # before walking their children, including on Windows.
        pending = [p]
        while pending:
            for item in pending.pop().iterdir():
                if _ordinary(item):
                    pending.append(item)
    return p


def _events(path):
    if path is None:
        return None
    p = _input(path)
    for src in joint.load(p).get("sources", []):
        name = src["path"]
        if name != "@model":
            part = Path(name)
            require(
                not part.anchor and ".." not in part.parts and "\\" not in name,
                "local relative source required",
            )
            _input(joint.ROOT / part)
    return p


def _admitted(case, entry):
    require(
        entry.get("action") == "profile_and_tune"
        and entry.get("case_sha256") == digest(case)
        and entry.get("target_sha256") == case["model"]["config_sha256"]
        and bound_sha(entry.get("admission_sha256"))
        and entry.get("selected")
        and entry.get("integration_gaps") == []
        and entry.get("device_requested") is False
        and entry.get("deployment_permitted") is False
        and entry.get("operator_change_authorized") is False,
        "need the admitted transition for this exact target and case",
    )
    require(
        not entry.get("failed_quality")
        and (
            entry["diagnostic_only"] is True
            or (
                entry["diagnostic_only"] is False
                and bound_sha(entry.get("baseline_sha256"))
                and entry.get("missed_goals")
            )
        )
        and ("checkpoints" in case) == ("checkpoints" in entry),
        "unreviewed or different baseline",
    )


def _bind(case, entry, profile, policy, capture):
    supplied = policy is not None
    opts = deepcopy(policy) if supplied else joint.defaults(case, profile)
    require(
        opts.get("scope") == "offline"
        and not {"operator_sha256", "approved_patch_sha256"}.intersection(opts),
        "offline configuration ranking only",
    )
    integration = entry.get("integration", {})
    refs = dict(
        transition_sha256=digest([entry["admission_sha256"], entry.get("baseline_sha256")]),
        implementation_sha256=digest([entry["selected"], integration.get("binding_sha256")]),
    )
    pair = entry.get("checkpoints")
    if pair:
        refs.update(
            weights_sha256=pair["target"]["weights_sha256"],
            tokenizer_bundle_sha256=pair["target"]["tokenizer_bundle_sha256"],
        )
        if pair["target_references"]:
            refs["references"] = pair["target_references"]
    else:
        require(
            "tokenizer_bundle_sha256" not in opts and "weights_sha256" not in opts,
            "unverified target files",
        )
    runtimes = [obj["runtime_sha256"] for obj in (entry, integration) if "runtime_sha256" in obj]
    if capture:
        runtimes.append(capture["plan"]["identity_sha256"])
    if runtimes:
        require(len(set(runtimes)) == 1, "profile, baseline or integration runtime drift")
        refs["runtime_sha256"] = runtimes[0]
    for key, value in refs.items():
        if not supplied and key in ("runtime_sha256", "references"):
            opts[key] = value
        require(opts.setdefault(key, value) == value, "different transition or runtime policy")
    return opts


def _after(case, source, before, result, receipt, path, events, model):
    require(
        result["observations"]
        and not result["observations"][-1]["hard_failures"]
        and not joint.mix.missed(result["observations"][-1]),
        "after profile requires a valid screened treatment",
    )
    cfg = result["requests"][-1]["treatment"]
    current = joint.trace(path, cfg["tp"] * cfg["dp"] * cfg["pp"], activation_settings(case, cfg))
    paired = (source / "receipt.json").is_file()
    require(
        paired == (path / "receipt.json").is_file() and not (path / "rewrite-msprof.json").exists(),
        "incompatible profile sources",
    )
    phase = receipt.get("reprofile_phase", "decode")
    current = joint._paired_profile(
        current,
        receipt,
        phase,
        attributed="attribution" in before,
        events=events,
        model_path=model,
        plain_trace=not paired,
    )
    comparison = joint.contrast(before, current)
    if paired:
        detail = switch_reprofile.pair(source, path, target=phase)
        require(switch_reprofile.retained(case, detail), "incomplete paired profile")
        comparison["phase_compare"] = detail
    return dict(comparison, evidence_sha256=current["evidence_sha256"])


def _operator_review(job, case, profile, policy, model, decision):
    """Reuse the graph/codegen path without installing or inserting a treatment."""
    require(
        type(job) is dict
        and "out" in job
        and job.keys() <= {"out", "catalog", "config", "binding"},
        "expected private operator review inputs",
    )
    if decision["action"] != "screen" or profile["dominant"] != "compute":
        return dict(action="keep_joint_decision")
    if profile["source"] in ("arrival_msprof", "rewrite_msprof"):
        return dict(action="review_instrumented_site")
    bound = switch_traffic.opportunity(profile, policy)
    if not bound.get("known"):
        return dict(action="require_critical_path_and_source_map")
    if bound["cannot_reach"] or bound["removable_upper"] <= 0 or not bound["exposed"]:
        return dict(action="insufficient_operator_opportunity")
    if not model or not job.get("catalog"):
        return dict(action="map_source_and_catalog")
    require(
        hashlib.sha256(model.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == bound["source"]["sha256"],
        "different critical path source",
    )
    catalog = _input(job["catalog"])
    config = _input(job["config"]) if job.get("config") else None
    require(
        config is not None or profile["hotspots"][0]["label"] != "rms_norm_gated",
        "need target hybrid configuration",
    )
    if config is not None:
        require(
            hashlib.sha256(config.read_bytes()).hexdigest() == case["model"]["config_sha256"],
            "wrong operator model configuration",
        )
    out = _local(job["out"])
    for folder in reversed(out.parents):
        require(_ordinary(folder), "expected private output parent")
    out.mkdir(mode=0o700, exist_ok=False)
    result = joint.operator(out, profile, model, catalog, config, job.get("binding"))
    return dict(
        result,
        deployment_permitted=False,
        synthetic=profile["synthetic"],
        profile_sha256=profile["evidence_sha256"],
        catalog_sha256=hashlib.sha256(catalog.read_bytes()).hexdigest(),
    )


def _space(case, reserves):
    """Keep the original design for standalone work and other model families."""
    if reserves is None or case["model"]["architecture"] != "qwen3_5":
        return switch_space.enumerate_space(case)
    require(
        isinstance(reserves, dict)
        and digest(reserves) == case.get("rewrite_reserves_sha256")
        and isinstance(reserves.get("quotes"), dict),
        "missing or different rewrite reservation",
    )
    # Dispatch has screened these settings against both tokenizers. Recheck
    # their bounded design and screening demand here. joint_rank.plan then
    # rebuilds the complete book and verifies every quote and checkpoint.
    return switch_large_search.reviewed_space(case, reserves["quotes"])


def rank(
    case,
    transition,
    profile_dir,
    *,
    events=None,
    model=None,
    policy=None,
    receipts=(),
    after=None,
    after_events=None,
    rewrite_reserves=None,
    screen_allocation=None,
    screen_allocation_sha256=None,
    operator_review=None,
):
    """Rebuild the ranking and verify every earlier offline request and receipt."""
    _admitted(case, transition)
    require(
        type(receipts) in (tuple, list)
        and all(type(r) is dict and r.get("scope") == "offline" for r in receipts),
        "offline screening receipts required",
    )
    require(
        (after is None or receipts) and (after_events is None or (after and events)),
        "unpaired post-treatment evidence",
    )
    source = _input(profile_dir, folder=True)
    model = _input(model) if model is not None else None
    events = _events(events)
    space = _space(case, rewrite_reserves)
    count = space["baseline_estimate"]["devices"]
    linked = "rewrite_profile_sha256" in case
    capture = None
    require(
        linked == (source / "rewrite-msprof.json").is_file(),
        "need the exact linked rewrite profile",
    )
    if linked:
        import switch_rewrite_msprof

        require(
            events is None and after is None and not (source / "receipt.json").exists(),
            "keep instrumented rewrite captures separate",
        )
        profile = switch_rewrite_msprof.profile(case, source, model_path=model)
    else:
        require(model is None or events is not None, "model needs a source attribution")
        profile = joint.trace(source, count, activation_settings(case, case["baseline"]))
        if (source / "receipt.json").is_file():
            capture = joint.load(source / "receipt.json")
            require(
                digest(capture["profile"]) == digest(profile)
                and capture["plan"]["treatment_sha256"]
                == digest(activation_settings(case, case["baseline"]))
                and capture["plan"]["expected_ranks"] == count,
                "profile changed during replay",
            )
        if events:
            profile = joint._attributed_after(profile, events, model)
            if model:
                pin = hashlib.sha256(model.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                require(
                    any(s["sha256"] == pin for s in profile["attribution"]["source_map"]),
                    "different model source",
                )
    require(profile["observed_ranks"] == count, "incomplete profile ranks")
    opts = _bind(case, transition, profile, policy, capture)
    diagnostic = linked and screen_allocation is not None
    result = switch_joint_rank.plan(
        case,
        space,
        profile,
        opts,
        receipts,
        rewrite_reserves=rewrite_reserves,
        screen_allocation=screen_allocation,
        screen_allocation_sha256=screen_allocation_sha256,
        screen_diagnostic=source if diagnostic else None,
        screen_model=model if diagnostic else None,
    )
    decision = result["decision"]
    comparison = None
    if after is not None:
        comparison = _after(
            case,
            source,
            profile,
            result,
            receipts[-1],
            _input(after, folder=True),
            _events(after_events),
            model,
        )
    return dict(
        result,
        **(
            {
                "operator_review": _operator_review(
                    operator_review, case, profile, opts, model, decision
                )
            }
            if operator_review is not None
            else {}
        ),
        schema="switch-large-rank/v1",
        action=decision["action"],
        next_request=decision.get("request"),
        remaining=decision["remaining"],
        dominant=profile["dominant"],
        features=profile["features"],
        synthetic_trace=profile["synthetic"],
        profile_sha256=profile["evidence_sha256"],
        profile_source=profile["source"],
        profile_binding="rewrite" if linked else "capture" if capture else "standalone",
        opportunity=switch_traffic.opportunity(profile, opts),
        after=comparison,
        policy=opts,
        policy_sha256=digest(opts),
        space_sha256=digest(space),
        transition_sha256=digest(transition),
        receipts_sha256=list(map(digest, receipts)),
        result_sha256=digest(result),
        **({"joint_keys": sorted(result)} if rewrite_reserves is not None else {}),
        enumerated=space["evaluated"],
        feasible=len(space["candidates"]),
        rejected=space["rejected"],
        scripts={
            name: script_id("switch_" + name + ".py")
            for name in (
                "large_rank",
                "large_search",
                "joint",
                "joint_rank",
                "joint_evidence",
                "profile",
                "space",
            )
        },
        diagnostic_only=True,
        operator_change_authorized=False,
        service_evidence=False,
        quality_evidence=False,
        performance_evidence=False,
    )

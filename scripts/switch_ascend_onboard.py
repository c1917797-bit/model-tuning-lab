"""Build a private, unpriced Ascend review from two checkpoint directories on CPU."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re

import switch_arch
import switch_ascend_control_pick as pick
import switch_ascend_references as refs
import switch_ascend_screen_check as checks
import switch_ascend_screen_source as screen
import switch_ascend_state as state
import switch_checkpoint as checkpoint
import switch_checkpoint_origin as origin
import switch_large_pair as pair
import switch_pair_intake as intake
import switch_planner
import switch_space
from switch_trial import digest, require

SIDES = intake.SIDES
_FIELDS = {
    "hardware",
    "baseline",
    "limits",
    "space",
    "max_trials",
    "max_candidates",
    "chunked_prefill",
    "workloads",
}


def _inputs(policy, listings):
    refs.require_service_data(policy)
    timed = {"traffic", "batch_timeout_ms"} if "traffic" in policy else set()
    require(
        policy.keys() - timed == _FIELDS | {"models", "framework"}
        and policy["models"].keys() == listings.keys() == set(SIDES)
        and type(policy["framework"]) is str
        and policy["framework"].strip()
        and [w["batch"] for w in policy["workloads"]] == list(pair.dataset.WIDTHS),
        "need the two model snapshots, unpriced search settings and four screening widths",
    )
    pair.search.capacity.screen_trace(policy)
    screen.cohort._demand(policy, False)
    ids = {}
    for side in SIDES:
        row = policy["models"][side]
        require(
            row.keys() == {"name", "revision", "listing_sha256"}
            and type(row["name"]) is str
            and 0 < len(row["name"]) <= 200
            and row["name"] == row["name"].strip()
            and type(row["revision"]) is str
            and re.fullmatch("[a-f0-9]{40}", row["revision"])
            and row["revision"] != "0" * 40,
            "need an explicit model name and a full source revision",
        )
        origin._listing(listings[side], row["listing_sha256"])
        ids[side] = (row["name"], row["revision"])
    return ids


def _profiles(roots, report, policy):
    pins = report["draft"]["case"]["checkpoints"]
    old_arch = report["architectures"]["source"]
    old_model = intake._model(
        old_arch,
        report["manifests"]["source"],
        pins["source"],
        intake._metadata(roots["source"] / "config.json", old_arch),
    )
    shared = dict(schema="switch-space/v1", **{k: policy[k] for k in _FIELDS})
    old = deepcopy(dict(shared, model=old_model))
    case = deepcopy(dict(shared, **report["draft"]["case"]))
    for field in ("traffic", "batch_timeout_ms"):
        if field in policy:
            case[field] = deepcopy(policy[field])
    for profile in (old, case):
        model = profile["model"]
        model["framework"] = policy["framework"]
        require(model["dtype"] == "BF16", "Ascend engine requires bfloat16")
        switch_space._validate(profile)
    refs.check_case(roots["target"], case)
    return old, case


def _capacity(roots, report, old, case, tokens):
    results = {}
    for role, side in pair.prep.SIDES.items():
        profile = old if role == "old" else case
        manifest = report["manifests"][side]
        layout = pair.layout.inspect(roots[side])
        require(layout["status"] == "index_keys_match", "unsupported or incomplete 27B layout")
        results[role] = pair.search.search(
            profile,
            report["architectures"][side],
            layout,
            manifest,
            tokens[role],
        )
    return results


def _budget_revision(capacity, case):
    """Cover both fixed cohorts, the planned calibration groups and native scheduling."""
    estimates = {role: row["baseline_estimate"] or {} for role, row in capacity.items()}
    if not all(
        row.get("feasible") is True or row.get("reason") in ("fixed_token_budget", "token_budget")
        for row in estimates.values()
    ):
        return None
    peaks = {role: row["peak_tokens"] for role, row in estimates.items()}
    base = case["baseline"]
    chunked = case.get("chunked_prefill", True)
    # Each planned group has equal lengths. Both actual tokenizers are
    # independently checked later, including unequal source lengths.
    screening = {}
    for row in case["workloads"]:
        lanes = (row["batch"] + base["dp"] - 1) // base["dp"]
        width = row["input_tokens"]
        block = min(width, base["prefill_chunk"]) if chunked else width
        screening[str(row["batch"])] = lanes * max(block, 1 + base["mtp"])
    limits = dict(
        fixed=max(max(group.values()) for side in peaks.values() for group in side.values()),
        screening=max(screening.values()),
        scheduler=max(
            base["max_num_seqs"] * (1 + base["mtp"]),
            base["prefill_chunk"] if chunked else base["max_model_len"],
        ),
    )
    needed = max(limits.values())
    if needed <= base["max_num_batched_tokens"]:
        return None
    allowed = [n for n in case["space"]["max_num_batched_tokens"] if n >= needed]
    if not allowed:
        return None
    return dict(
        reason=max(limits, key=limits.get) + "_token_budget",
        before=base["max_num_batched_tokens"],
        proposed=min(allowed),
        required=needed,
        limits=limits,
        screening=screening,
        peaks=peaks,
    )


def _treatments(case, configs):
    """Fixed groups consume engine arguments, not the planner's traffic labels."""

    def key(cfg):
        return digest(pick.options(case, cfg))

    seen = {key(case["baseline"])}
    for cfg in configs:
        identity = key(cfg)
        if identity not in seen:
            yield deepcopy(cfg)
            seen.add(identity)


def replica_choices(case, replicas, ordinary):
    """Apply the same per-layout checks to a preview and a freshly rebuilt handoff."""
    require(case.get("target_replicas") is True, "missing external replica context")
    rejected = deepcopy(replicas["deferred"])
    accepted, compatible = [], []
    for row in replicas["candidates"]:
        cfg = row["config"]
        try:
            refs.review.target_layout(cfg)
            refs.host.replica_screen.preflight(
                case, dict(cfg, chunked_prefill=case.get("chunked_prefill", True))
            )
        except ValueError as exc:
            rejected.append(dict(config_sha256=digest(cfg), reasons=[str(exc)]))
        else:
            accepted.append(row)
    for row in ordinary:
        try:
            refs.review.paired_layout(row["config"])
        except ValueError as exc:
            rejected.append(dict(config_sha256=digest(row["config"]), reasons=[str(exc)]))
        else:
            compatible.append(row)
    return dict(screen_sha256=digest(replicas), candidates=accepted, deferred=rejected), compatible


def _replica_preview(root, report, case, tokens, ordinary):
    """The replica marker is local to this capacity calculation, never part of the draft case."""
    preview = dict(
        requires_opt_in=True,
        reviewed=False,
        prepriced=False,
        device_requested=False,
        deployment_permitted=False,
        candidates=[],
        deferred=[],
    )
    try:
        pick.check_mode(case, True)
        refs.review.paired_layout(case["baseline"])
    except ValueError as exc:
        return dict(preview, status="unsupported", reasons=[str(exc)])
    if not any(n > 1 for n in case["space"]["dp"]):
        return dict(preview, status="no_candidate", reasons=["external_dp_not_in_space"])
    routed = dict(case, target_replicas=True)
    fixed = pair.search.capacity.fixed_profile(routed)
    if not pair.search.capacity.routed(fixed, "new_optimized"):
        return dict(preview, status="unsupported", reasons=["unverified_replica_routing"])
    space = pair.search.search(
        routed,
        report["architectures"]["target"],
        pair.layout.inspect(root),
        report["manifests"]["target"],
        tokens,
        fixed_arm="new_optimized",
    )
    replicas = pick.propose(case, space, tokens, coordinated_dp=True)
    choices, _ = replica_choices(routed, replicas, ordinary)
    preview.update(
        choices,
        capacity_sha256=digest(space),
        capacity_rejections=space["rejected"],
        truncated=space["truncated"],
        outside_shortlist=space["outside_shortlist"],
    )
    if not replicas["selected"] or not choices["candidates"]:
        reasons = replicas["native_issues"] or ["no_eligible_target_replica_layout"]
        return dict(preview, status="no_candidate", reasons=reasons)
    return dict(
        preview, status="review_required", reasons=["external_dp_requires_independent_review"]
    )


def _assemble(roots, report, policy, listings, catalog, paths):
    origins = {
        side: origin.compare(
            report["manifests"][side],
            listings[side],
            expected_sha256=policy["models"][side]["listing_sha256"],
        )
        for side in SIDES
    }
    result = dict(
        schema="switch-ascend-onboard/v1",
        origins=origins,
        policy_sha256=digest(policy),
        release_identity_verified=False,
        reviewed=False,
        device_requested=False,
        deployment_permitted=False,
        timing_measured=False,
        operator_change_authorized=False,
        old_best_verified=False,
        tokenizer_changed=report["tokenizer_changed"],
        layout_gaps=report["layout_gaps"],
        changed=report["changed"],
    )
    if any(v["status"] != "match" for v in origins.values()):
        return dict(result, action="review_origin")
    require(not report["same_weight_content"], "same weight content on both sides")
    arch = switch_arch.build_architecture(roots["source"], roots["target"], catalog)
    require(
        set(catalog)
        == {
            "reviewed",
            "source_sha256",
            "target_sha256",
            "evidence",
            "cost_unit",
            "options",
            "interactions",
        }
        and all(arch[k]["sha256"] == report["architectures"][k]["sha256"] for k in SIDES),
        "need a matching configuration-only catalog",
    )
    old, case = _profiles(roots, report, policy)
    state_info, tokens = pair._encode(roots, report)
    require(state_info["status"] == "encoded", "review both tokenizer and stop contracts")
    result.update(
        cover=switch_planner.cover(**arch["graph"]),
        config_catalog_sha256=digest(catalog),
        capacity=_capacity(roots, report, old, case, tokens),
    )
    revision = _budget_revision(result["capacity"], case)
    if revision:
        result["baseline_revision"] = revision
        for profile in (old, case):
            profile["baseline"]["max_num_batched_tokens"] = revision["proposed"]
        refs.check_case(roots["target"], case)
        result["capacity"] = _capacity(roots, report, old, case, tokens)
    if not all(
        (row["baseline_estimate"] or {}).get("feasible") is True
        for row in result["capacity"].values()
    ):
        return dict(result, action="revise_baseline")
    state._freeze(roots["target"], case, None, 3, 3)
    result["source_control"] = pick.propose(old, result["capacity"]["old"], tokens["old"])
    result["target_control"] = pick.propose(case, result["capacity"]["new"], tokens["new"])
    if any(result[key]["native_issues"] for key in ("source_control", "target_control")):
        return dict(result, action="revise_baseline")
    caps = [w["output_tokens"] for w in case["workloads"]]
    sizes = [[{"input_tokens": w["input_tokens"]}] * w["batch"] for w in case["workloads"]]

    def fits(profile, cfg):
        return switch_space.estimate(profile, cfg)["feasible"] and checks.fits(
            cfg, profile["chunked_prefill"], sizes, caps
        )

    if not all(fits(profile, profile["baseline"]) for profile in (old, case)):
        return dict(result, action="revise_screening")
    # Keep the capacity frontier intact. A single synchronous driver cannot start every layout.
    ordinary = result["target_control"]["candidates"]
    configs = (row["config"] for row in ordinary)
    result["treatments"] = list(_treatments(case, configs))
    result["target_replica_preview"] = _replica_preview(
        roots["target"], report, case, tokens["new"], ordinary
    )
    if not result["treatments"] and result["target_replica_preview"]["status"] != "review_required":
        return dict(result, action="revise_search_space")
    # A config-only catalog cannot attest to the newly added checkpoint pins.
    proposed = deepcopy({**catalog, **report["draft"]["catalog"], "reviewed": False})
    result.update(
        action="review_inputs",
        case=case,
        old=old,
        catalog=proposed,
        case_sha256=digest(case),
        pending=[
            "release_provenance",
            "catalog_review",
            "hardware_and_image",
            "old_best",
            "native_references",
            "metered_quotes",
            "integration",
            "device_grant",
        ],
    )
    if not result["treatments"]:
        result["pending"].append("target_replica_review")
    if report["layout_gaps"]:
        result["pending"].append("independent_layout_references")
    if revision:
        result["pending"].append("baseline_revision")
    if paths is None:
        result["pending"].append("screen_source")
    else:
        cohort = screen.build(roots["target"], paths, case=case)
        require(
            cohort["case_sha256"] == digest(case)
            and cohort["tokenizer"]["tokenizer_bundle_sha256"]
            == case["checkpoints"]["target"]["tokenizer_bundle_sha256"],
            "screening cohort does not match the unpriced case",
        )
        slots = refs._slots(cohort, expected_screen_sha256=digest(cohort))
        result["screen_slots_sha256"] = {}
        for side, profile in (("source", old), ("target", case)):
            encoded = deepcopy(slots)
            settings = profile["baseline"]
            checks.encode(
                roots[side],
                profile,
                case["checkpoints"][side],
                side,
                cohort,
                encoded,
                settings,
                caps,
            )
            if side == "target":
                require(
                    all(
                        s["input_tokens"] == w["input_tokens"]
                        for group, w in zip(encoded, case["workloads"])
                        for s in group
                    ),
                    "screening lengths changed",
                )
            estimate = checks.estimate(profile, settings, profile["chunked_prefill"], encoded, caps)
            require(estimate["feasible"], "screening does not fit the selected baseline")
            result["screen_slots_sha256"][side] = digest(encoded)
        result.update(cohort=cohort, cohort_sha256=digest(cohort))
    return result


def _snapshot(roots):
    return {k: (checkpoint._inventory(p), checkpoint._read(p)[1]) for k, p in roots.items()}


def prepare(source, target, *, policy, listings, catalog=None, paths=None, rootfs=None):
    """Scan once per side. No cached manifests, caller-supplied measurements or launches."""
    ids = _inputs(policy, listings)
    roots = {k: intake._local(p).absolute() for k, p in zip(SIDES, (source, target))}
    require(
        all(p.is_dir() for p in roots.values()) and not roots["source"].samefile(roots["target"]),
        "need two distinct local checkpoints",
    )
    if catalog is None:
        catalog = json.loads(pair.CATALOG.read_bytes(), object_pairs_hook=checkpoint._unique)
    snap = _snapshot(roots)
    report = intake.intake(**roots, source_id=ids["source"], target_id=ids["target"])
    result = _assemble(roots, report, policy, listings, catalog, paths)
    if rootfs is not None and result["action"] == "review_inputs":
        from switch_ascend_aux_review import attach

        result = attach(
            roots["source"],
            roots["target"],
            rootfs=rootfs,
            draft=result,
            manifests=report["manifests"],
        )
    require(snap == _snapshot(roots), "checkpoint pair changed during onboarding")
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name in SIDES:
        cli.add_argument(name, type=Path)
        cli.add_argument("--" + name + "-listing", type=Path, required=True)
    for name in ("policy", "out", "catalog", "screen_paths", "rootfs"):
        cli.add_argument(
            "--" + name.replace("_", "-"), type=Path, required=name in ("policy", "out")
        )
    args = cli.parse_args(argv)
    out = screen._output(args.out)
    require(
        not out.exists()
        and (args.rootfs is None or args.rootfs.resolve() not in out.resolve().parents)
        and all(p.resolve() not in out.resolve().parents for p in (args.source, args.target)),
        "need a new output outside both checkpoints",
    )

    def read(path):
        return json.loads(intake._local(path).read_bytes(), object_pairs_hook=checkpoint._unique)

    result = prepare(
        args.source,
        args.target,
        policy=read(args.policy),
        listings={s: intake._local(getattr(args, s + "_listing")).read_bytes() for s in SIDES},
        catalog=read(args.catalog) if args.catalog else None,
        rootfs=args.rootfs,
        paths={k: intake._local(v) for k, v in read(args.screen_paths).items()}
        if args.screen_paths
        else None,
    )
    data = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    with os.fdopen(os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(data)
    print(
        json.dumps(
            dict(action=result["action"], draft_sha256=digest(result), device_requested=False)
        )
    )
    return 0 if result["action"] == "review_inputs" else 3


if __name__ == "__main__":
    raise SystemExit(main())

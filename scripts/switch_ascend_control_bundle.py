"""Resume a pinned pair and prepare the missing source comparison, without a device."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import switch_ascend_aux_review as auxiliary
import switch_ascend_control as control
import switch_ascend_onboard as onboard
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


def _screen(roots, draft, manifests, *, coordinated_dp=False, target_replicas=False):
    case, old = draft["case"], draft["old"]
    report = dict(
        architectures={k: onboard.switch_arch.inspect_config(p) for k, p in roots.items()},
        manifests=manifests,
    )
    status, tokens = onboard.pair._encode(roots, report)
    require(status["status"] == "encoded", "need both current tokenizers")
    screens = onboard._capacity(roots, report, old, case, tokens)
    require(digest(screens) == digest(draft["capacity"]), "changed capacity screen")

    def routed_screen(profile, key, side):
        # The original onboarding draft predates any replica selection. Rebuild
        # its explicit external-DP alternative only after checking that draft.
        return onboard.pair.search.search(
            profile,
            report["architectures"][side],
            onboard.pair.layout.inspect(roots[side]),
            manifests[side],
            tokens[key],
            fixed_arm=control.TREATMENT,
        )

    if coordinated_dp:
        screens["old"] = routed_screen(
            control.control_case(case, old, coordinated_dp=True), "old", "source"
        )
    result = {
        label: control.pick.propose(
            profile, screens[key], tokens[key], coordinated_dp=coordinated_dp and label == "source"
        )
        for label, key, profile in (("source", "old", old), ("target", "new", case))
    }
    if target_replicas:
        result["target_replicas"] = control.pick.propose(
            case,
            routed_screen(dict(case, target_replicas=True), "new", "target"),
            tokens["new"],
            coordinated_dp=True,
        )
    return result


def _contracts(plan, root, cohort, bindings, timeout_s):
    cfg = plan["preflight"]["profiles"]["configs"][control.TREATMENT]
    inventory = plan["preflight"]["manifests"]["target"]
    counterpart = control.prep.capacity.fixed_profile(bindings["case"])
    require(
        (cfg["dp"] > 1) is bindings["coordinated_dp"]
        and cohort["case"].get("coordinated_dp", False) is bindings["coordinated_dp"]
        and digest(counterpart) == digest(plan["preflight"]["profiles"]["old"]),
        "different control mode in contract inputs",
    )
    results = {}
    for name in control.pricing.ARMS:
        coordinated = bindings["coordinated_dp"] and name == control.TREATMENT
        receipt = control.calibration._contract(
            root,
            cohort,
            name=name,
            old=counterpart,
            image=bindings["image"],
            archive_sha256=bindings["archive_sha256"],
            hardware_sha256=bindings["hardware_sha256"],
            config=cfg if name == control.TREATMENT else None,
            expected_cohort_sha256=digest(cohort),
            inventory=inventory,
            timeout_s=timeout_s,
            **({"coordinated_dp": True} if coordinated else {}),
        )
        require(
            receipt["capacity"]["feasible"] is True
            and receipt.get("coordinated_dp", False) is coordinated
            and (receipt["config"]["dp"] > 1) is coordinated
            and receipt["arm"]
            == {k: v for k, v in plan["arms"][name].items() if k != "stop_contract"}
            and receipt["case_sha256"] == digest(plan["preflight"]["profiles"]["new"]),
            "infeasible or differently bound control calibration",
        )
        results[name] = receipt
    return results


def prepare(
    source,
    target,
    *,
    rootfs,
    draft,
    expected_draft_sha256,
    paths,
    hardware_sha256=None,
    review=None,
    expected_review_sha256=None,
    timeout_s=120,
    coordinated_dp=False,
):
    """Before independent approval reuse pinned manifests only for unpriced preparation."""
    require(
        bound_sha(expected_draft_sha256)
        and digest(draft) == expected_draft_sha256
        and (review is None) == (expected_review_sha256 is None)
        and (hardware_sha256 is None or bound_sha(hardware_sha256))
        and type(coordinated_dp) is bool
        and type(timeout_s) is int
        and 1 <= timeout_s <= 600,
        "need the pinned original draft and paired review inputs",
    )
    roots = dict(source=Path(source).absolute(), target=Path(target).absolute())
    require(roots["source"].resolve() != roots["target"].resolve(), "need distinct roots")
    ref = draft["auxiliary_reference"]
    manifests, packet = ref["manifests"], ref["packet"]
    auxiliary._inputs(roots, draft, manifests)
    _, image, files = auxiliary.source._source(rootfs)
    case, old = draft["case"], draft["old"]
    control.review.require_framework(image, case, old)
    require(
        digest(packet)
        == ref["packet_sha256"]
        == digest(auxiliary._report(draft, manifests, packet["export"]))
        and digest(image) == packet["export"]["image_sha256"]
        and packet["export"]["contract"] == auxiliary.source._mtp_contract(files["qwen3_5_mtp.py"]),
        "different reference bundle or image",
    )
    archive = hashlib.sha256(control.review.delivery.build()).hexdigest()
    control.review._image(image, archive)
    if review is not None:
        catalog = auxiliary.bind(
            source,
            target,
            rootfs=rootfs,
            draft=draft,
            manifests=manifests,
            packet=packet,
            review=review,
            expected_review_sha256=expected_review_sha256,
        )
    before = onboard._snapshot(roots)
    base = control.control_case(case, old, coordinated_dp=coordinated_dp)
    choices = _screen(roots, draft, manifests, coordinated_dp=coordinated_dp)
    cohort = onboard.screen.build(roots["source"], paths, case=base)
    cohort_pin = digest(cohort)
    require(cohort["case_sha256"] == digest(base), "different source screening case")
    slots = onboard.refs._slots(cohort, expected_screen_sha256=cohort_pin)
    cfg = choices["source"]["selected"]
    pending = []
    if cfg is None:
        pending.append("revise_control_space")
    if review is None:
        pending.append("independent_layout_references")
    if hardware_sha256 is None:
        pending.append("hardware_identity")
    proposal = dict(
        schema="switch-ascend-control-bundle/v1",
        draft_sha256=expected_draft_sha256,
        choices=choices,
        cohort=cohort,
        cohort_sha256=cohort_pin,
        image=image,
        archive_sha256=archive,
        hardware_sha256=hardware_sha256,
        layout_review_sha256=expected_review_sha256,
        pending=pending,
        source_slots_sha256=digest(slots),
        source_sha256=script_id("switch_ascend_control_bundle.py"),
        timing_measured=False,
        service_evidence=False,
        reviewed=False,
        old_best_verified=False,
        device_requested=False,
        deployment_permitted=False,
    )
    if pending:
        proposal.update(action="review_inputs")
    else:
        bindings = dict(
            case=case,
            old=old,
            coordinated_dp=coordinated_dp,
            image=image,
            archive_sha256=archive,
            hardware_sha256=hardware_sha256,
            auxiliary_layouts=catalog["auxiliary_layouts"],
        )
        plan = control.prepare(**roots, **bindings)
        require(
            plan["preflight"]["profiles"]["configs"][control.TREATMENT] == cfg,
            "fresh plan selected a different control",
        )
        contracts = _contracts(plan, roots["source"], cohort, bindings, timeout_s)
        proposal.update(
            action="review_calibrations",
            plan=plan,
            contracts=contracts,
            plan_sha256=digest(plan),
            contract_sha256={k: digest(c) for k, c in contracts.items()},
            auxiliary_layouts=deepcopy(bindings["auxiliary_layouts"]),
            pending=[
                "review_cohort",
                "independent_grants",
                "metered_calibrations",
                "source_comparison",
            ],
        )
    require(before == onboard._snapshot(roots), "model roots changed during control preparation")
    return proposal


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path)
    for k in ("rootfs", "draft", "out", "screen-paths"):
        cli.add_argument("--" + k, required=True, type=Path)
    cli.add_argument("--draft-sha256", required=True)
    cli.add_argument("--review", type=Path)
    cli.add_argument("--review-sha256")
    cli.add_argument("--hardware-sha256")
    cli.add_argument(
        "--coordinated-dp",
        action="store_true",
        help="only nominate a multi-frontend source treatment against the original DP1 control",
    )
    args = cli.parse_args(argv)
    out = onboard.screen._output(args.out)
    require(
        not out.exists()
        and all(p.resolve() not in out.parents for p in (args.source, args.target, args.rootfs)),
        "need fresh private output outside source, target and image",
    )

    def raw(path):
        return control.review.dispatch.ranking._input(path).read_bytes()

    def read(path):
        return json.loads(
            raw(path).decode("utf-8-sig"), object_pairs_hook=onboard.checkpoint._unique
        )

    result = prepare(
        args.source,
        args.target,
        rootfs=args.rootfs,
        draft=read(args.draft),
        expected_draft_sha256=args.draft_sha256,
        paths={k: Path(p) for k, p in read(args.screen_paths).items()},
        review=raw(args.review) if args.review else None,
        expected_review_sha256=args.review_sha256,
        hardware_sha256=args.hardware_sha256,
        coordinated_dp=args.coordinated_dp,
    )
    data = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    with os.fdopen(os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(data)
    print(
        json.dumps(
            dict(
                action=result["action"],
                pending=result["pending"],
                bundle_sha256=digest(result),
                device_requested=False,
            )
        )
    )
    return 0 if result["action"] == "review_calibrations" else 3


if __name__ == "__main__":
    raise SystemExit(main())

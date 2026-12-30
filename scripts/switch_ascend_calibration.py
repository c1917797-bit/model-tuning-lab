"""Short, metered four-width calibration before any fixed benchmark quote exists."""

from copy import deepcopy
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import switch_ascend_calibration_capture as capture
import switch_ascend_host as host
import switch_ascend_quote as quote
import switch_ascend_references as refs
import switch_ascend_review as review
from switch_ascend_lease import Meter, _flush, _private, _publish
import switch_rank_runtime as runtime
import switch_rewrite_preflight as prep
import switch_space
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

SCHEMA = "switch-ascend-calibration/v1"
PURPOSE = "quote_calibration"
WIDTHS = refs.dataset.WIDTHS
SCRIPTS = (
    "space",
    "rewrite_capacity",
    "ascend_calibration",
    "ascend_calibration_capture",
    "ascend_quote",
    "ascend_references",
    "rewrite_capture",
    "rewrite_execution",
    "rewrite_timing",
    "rewrite_engine",
    "rank_runtime",
)


def prepare(
    root,
    cohort,
    *,
    name,
    old,
    image,
    archive_sha256,
    hardware_sha256,
    expected_cohort_sha256,
    config=None,
    patch_sha256=None,
    timeout_s=120,
):
    """Freeze a single model and configuration. No prices or performance data required."""
    require(
        name in prep.ROLES
        and bound_sha(expected_cohort_sha256)
        and digest(cohort) == expected_cohort_sha256
        and type(timeout_s) is int
        and 1 <= timeout_s <= 600,
        "invalid calibration target, cohort or timeout",
    )
    case = cohort["case"]
    require(
        bound_sha(hardware_sha256)
        and hardware_sha256 != digest(["unbound", case["hardware"]])
        and digest(case["hardware"]) == digest(old["hardware"]),
        "unbound calibration hardware",
    )
    role = prep.ROLES[name]
    profile = old if role == "old" else case
    side = prep.SIDES[role]
    ref = case["checkpoints"][side]
    refs.require_service_data(profile["hardware"], profile["model"])
    require(
        "chunked_prefill" not in profile["baseline"]
        and ref["name"] == profile["model"]["name"]
        and ref["revision"] == profile["model"].get("revision", ref["revision"])
        and not any(profile.get(k) for k in ("synthetic", "fixture", "simulated", "demo"))
        and profile.get("scope") not in ("fixture", "cpu_diagnostic"),
        "need pinned service calibration inputs",
    )
    candidate = name == "new_optimized"
    require(
        candidate == (config is not None)
        and (patch_sha256 is None or candidate and bound_sha(patch_sha256)),
        "only a treatment can change settings or enable a patch",
    )
    settings = deepcopy(config if candidate else profile["baseline"])
    chunk = settings.pop("chunked_prefill", profile.get("chunked_prefill", True))
    devices = settings["tp"] * settings["pp"] * settings["dp"]
    host.launch.engine_args(root, settings, chunk, devices)
    require(
        not settings["prefix_cache"]
        and devices <= case["hardware"]["devices"]
        and devices == case["baseline"]["tp"] * case["baseline"]["dp"] * case["baseline"]["pp"]
        and (
            not candidate
            or prep.settings(settings, chunk)
            != prep.settings(case["baseline"], case.get("chunked_prefill", True))
        ),
        "different calibration budget or unchanged treatment",
    )
    native = review._image(image, archive_sha256)
    runtime_pin = (
        host.candidate_identity(image, archive_sha256, settings, chunk, patch_sha256)
        if candidate
        else native
    )
    slots = refs._slots(
        cohort, expected_screen_sha256=expected_cohort_sha256 if "screen_source" in cohort else None
    )
    caps = [w["output_tokens"] for w in case["workloads"]]
    require(
        tuple(map(len, slots)) == tuple(WIDTHS)
        and len(caps) == len(WIDTHS)
        and all(type(n) is int and n >= 2 for n in caps),
        "need four independent calibration groups",
    )
    root = Path(root).absolute()
    info = refs.checkpoint.inventory(root)
    require(
        refs.checkpoint.pin(info, ref["name"], ref["revision"]) == ref
        and info["config_sha256"] == profile["model"]["config_sha256"]
        and settings["max_model_len"] <= info["max_position_embeddings"],
        "different calibration checkpoint or position limit",
    )
    tok, pin, _, _ = refs.source._encoder(root, dict(model=profile["model"]), None)
    require(
        pin["tokenizer_bundle_sha256"] == ref["tokenizer_bundle_sha256"]
        and (side == "source" or pin == cohort["tokenizer"]),
        "changed calibration tokenizer",
    )
    for group, texts, cap in zip(slots, cohort["prompts"], caps):
        for slot, text in zip(group, texts):
            encoded = tok.encode(text, add_special_tokens=False)
            ids = encoded.ids
            require(
                ids
                and not encoded.overflowing
                and all(encoded.attention_mask)
                and not any(encoded.special_tokens_mask)
                and tok.decode(ids, skip_special_tokens=False) == text
                and (side == "source" or digest(ids) == slot["input_ids_sha256"])
                and len(ids) + cap + settings["mtp"] <= settings["max_model_len"],
                "lossy, changed or oversized calibration input",
            )
            slot.update(input_ids_sha256=digest(ids), input_tokens=len(ids))
        lanes = (len(group) + settings["dp"] - 1) // settings["dp"]
        lengths = [r["input_tokens"] for r in group]
        peak = prep.capacity._group(
            lengths,
            lanes,
            settings["prefill_chunk"] if chunk else max(lengths),
            settings["mtp"],
            cap,
        )
        require(
            lanes <= min(settings["batch"], settings["max_num_seqs"])
            and max(peak["step_tokens"], lanes * (1 + settings["mtp"]))
            <= settings["max_num_batched_tokens"],
            "insufficient calibration capacity",
        )
    # Keep infeasible layouts inspectable before authorization. They cannot launch.
    measured = [
        dict(
            batch=len(group),
            input_tokens=max(slot["input_tokens"] for slot in group),
            output_tokens=cap,
            weight=1,
        )
        for group, cap in zip(slots, caps)
    ]
    capacity = switch_space.estimate(
        dict(profile, workloads=measured, chunked_prefill=chunk), settings
    )
    arm = dict(
        model_sha256=ref["weights_sha256"],
        tokenizer_sha256=ref["tokenizer_bundle_sha256"],
        hardware_sha256=hardware_sha256,
        runtime_sha256=runtime_pin,
        devices=devices,
    )
    return dict(
        schema=SCHEMA,
        capacity=capacity,
        purpose=PURPOSE,
        name=name,
        arm=arm,
        patch_sha256=patch_sha256,
        config=settings,
        chunked_prefill=chunk,
        source_config=deepcopy(config),
        slots=slots,
        output_limits=caps,
        timeout_s=timeout_s,
        stop_ids=refs.templates.inspect_model(root)["stop_ids"],
        vocab_size=info["vocab_size"],
        image_sha256=digest(image),
        archive_sha256=archive_sha256,
        checkpoint=deepcopy(ref),
        cohort_sha256=expected_cohort_sha256,
        case_sha256=digest(case),
        old_sha256=digest(old),
        scripts={s: script_id("switch_" + s + ".py") for s in SCRIPTS},
    )


def _sample(meter, folder, contract, prompts, factory):
    """Quarantine an incomplete run, retaining the release journal separately."""
    require(
        not meter.state["closed"]
        and (meter.grant["scope"] == "cpu_test" or contract["capacity"]["feasible"] is True)
        and not meter.report()["pending"]
        and digest(contract) == meter.grant["review_sha256"]
        and contract["arm"]["devices"] == len(meter.grant["resources"])
        and contract["arm"]["hardware_sha256"] == meter.grant["hardware_sha256"],
        "unreviewed or previously used calibration allocation",
    )
    try:
        sample = meter.begin(PURPOSE, dict(contract_sha256=digest(contract)))
        require(not meter.state["closed"], "concurrent calibration settlement")
        raw = capture.capture(factory, contract, prompts, sample, meter.guard)
        proof = _publish(folder, 0, raw)
        _flush(folder)
        lease = meter.finish(proof)
    except BaseException as exc:
        meter.abort()
        host.cycle._record(
            folder / "failure.json",
            dict(error=type(exc).__name__, contract_sha256=digest(contract)),
        )
        raise
    bill = meter.assert_released()
    result = dict(contract=contract, original=raw, proof_sha256=proof, lease=lease, settlement=bill)
    pin = _publish(folder, 1, result)
    _flush(folder)
    return result, pin


def _rates(raw, lease, contract):
    groups = capture.verify(contract, raw, lease["lease_sha256"])
    require(
        lease["start_ns"] <= raw["started_ns"] < raw["released_ns"] <= lease["end_ns"],
        "calibration clocks outside lease",
    )
    # Price a fresh launch at every width. Bound each inter-group pause separately.
    ends = [max(row["end_ns"] for row in g["requests"]) for g in groups]
    startup = groups[0]["start_ns"] - lease["start_ns"]
    release = lease["end_ns"] - ends[-1]
    result = []
    for i, (width, group) in enumerate(zip(WIDTHS, groups)):
        cell = quote.estimate_batch(
            [group],
            batch=width,
            startup_ns=startup,
            release_ns=release,
            mtp=contract["config"]["mtp"],
        )
        if i:
            cell["group_ns"] += group["start_ns"] - ends[i - 1]
        quote.cost._rate(cell, width, contract["config"]["mtp"])
        result.append(cell)
    return result


def rates(result, *, expected_sha256, expected_contract_sha256):
    """Only a separately reviewed, settled Ascend run can provide planning inputs."""
    require(digest(result) == expected_sha256, "changed calibration result")
    contract, raw, lease, bill = (
        result[k] for k in ("contract", "original", "lease", "settlement")
    )
    proof = digest(raw)
    require(bill["scope"] == "ascend", "need Ascend calibration receipts")
    require(
        digest(contract) == expected_contract_sha256
        and contract["capacity"]["feasible"] is True
        and contract["schema"] == SCHEMA
        and contract["purpose"] == PURPOSE
        and result["proof_sha256"] == proof
        and lease["release_sha256"] == digest([lease["lease_sha256"], proof, lease["end_ns"]])
        and lease["devices"] == contract["arm"]["devices"]
        and lease["hardware_sha256"] == contract["arm"]["hardware_sha256"]
        and lease["clock_sha256"] == bill["clock_sha256"]
        and bound_sha(bill["head_sha256"])
        and bound_sha(bill["allocation_sha256"])
        and bill["settlements"] == 1
        and not bill["pending"]
        and not bill["overrun_card_ns"]
        and bill["by_purpose_card_ns"] == {PURPOSE: bill["settled_card_ns"]}
        and bill["settled_card_ns"] == (lease["end_ns"] - lease["start_ns"]) * lease["devices"] > 0,
        "incomplete calibration settlement",
    )
    return _rates(raw, lease, contract)


def run(
    root,
    cohort,
    folder,
    *,
    shared,
    grant,
    grant_sha256,
    approve,
    archive,
    archive_sha256,
    release,
    name,
    old,
    expected_cohort_sha256,
    config=None,
    patch=None,
    patch_sha256=None,
    timeout_s=120,
):
    """One independently granted Linux run, inside the existing external hard deadline."""
    require(
        sys.platform == "linux"
        and grant["scope"] == "ascend"
        and callable(approve)
        and (
            (patch is None and patch_sha256 is None)
            or (callable(patch) and bound_sha(patch_sha256) and name == "new_optimized")
        ),
        "need authorized Linux calibration and an explicitly bound patch",
    )
    meter = Meter(shared, grant=grant, grant_sha256=grant_sha256)
    meter.guard()
    physical, visible = os.getenv("ASCEND_VISIBLE_DEVICES"), os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    count = host._mapping(physical, visible, meter.grant)
    image = host.launch.audit_image("/", release)
    host.delivery.verify(archive, expected_sha256=archive_sha256, scripts=Path(__file__).parent)
    root = Path(root).absolute()
    folder = Path(folder).absolute()
    require(
        folder.resolve() == folder
        and root.resolve() == root
        and root not in (folder, *folder.parents)
        and refs.dataset.ROOT not in (folder, *folder.parents),
        "need separate private calibration storage",
    )
    snap = host._snapshot(root)
    cohort = deepcopy(cohort)
    contract = prepare(
        root,
        cohort,
        name=name,
        old=old,
        image=image,
        archive_sha256=archive_sha256,
        hardware_sha256=meter.grant["hardware_sha256"],
        expected_cohort_sha256=expected_cohort_sha256,
        config=config,
        patch_sha256=patch_sha256,
        timeout_s=timeout_s,
    )
    require(
        digest(contract) == meter.grant["review_sha256"] and contract["arm"]["devices"] == count,
        "unreviewed calibration contract",
    )
    require(contract["capacity"]["feasible"] is True, "infeasible calibration layout or memory")
    operation = dict(action=PURPOSE, contract=contract, grant_sha256=grant_sha256)
    require(approve(deepcopy(operation)) == digest(operation), "independent calibration denied")
    meter.guard()
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    _private(folder)
    role = prep.ROLES[name]
    cfg, chunk = contract["config"], contract["chunked_prefill"]
    profiles = {role: dict(chunked_prefill=chunk), "configs": {name: cfg}}

    def start(actual, settings, chunked):
        require(
            actual == name
            and digest(settings) == digest(cfg)
            and chunked is chunk
            and host._snapshot(root) == snap,
            "changed calibration activation",
        )
        return host._launch(
            meter,
            root=root,
            options=host.launch.engine_args(root, cfg, chunk, count),
            image=image,
            physical=physical,
            visible=visible,
            stops=contract["stop_ids"],
            timeout=timeout_s,
        )

    def audit(row):
        host.cycle._record(folder / (digest(row) + ".json"), row)

    controller = SimpleNamespace(
        plan=dict(arms={name: contract["arm"]}, preflight=dict(profiles=profiles)),
        count=count,
        pins=image["worker_pins"],
        timeout=timeout_s,
        start=start,
        patch=patch,
        audit=audit,
    )
    factory = runtime.make_factory(
        lambda n, s: host.FixedSession(controller, n, s), patch_sha256=patch_sha256, journal=audit
    )
    return _sample(meter, folder, contract, cohort["prompts"], factory)


def _screen_price(costs, remaining_card_ns, reprofile_s):
    # The quoted rates are planning bounds, not a transfer of an earlier allocation.
    require(
        type(remaining_card_ns) is int
        and 0 < remaining_card_ns < 2**63
        and type(reprofile_s) is int
        and reprofile_s > 0,
        "need fresh remaining credit and a separate reprofile reserve",
    )
    rows = [row for arm in costs for row in arm]
    ns = max(r["startup_ns"] + r["release_ns"] for r in rows)
    ns += max(sum(r["group_ns"] for r in arm) for arm in costs)
    price = dict(
        prefill_tps=min(r["prefill_tps"] for r in rows),
        decode_tps=min(r["decode_tps"] for r in rows),
        setup_s=(ns + 10**9 - 1) // 10**9,
        reprofile_s=reprofile_s,
        remaining_card_ns=remaining_card_ns,
        card_seconds=remaining_card_ns / 10**9,
    )
    draft = [r["draft_tps"] for r in rows if r["draft_tps"]]
    if draft:
        price["draft_tps"] = min(draft)
    return price


def draft(
    results,
    *,
    selection,
    selection_sha256,
    case,
    old,
    catalog,
    old_original,
    image,
    archive_sha256,
    hardware_sha256,
    patch_sha256=None,
):
    """Rebuild the unapproved dispatch body from the independently pinned calibrations."""
    require(
        bound_sha(selection_sha256)
        and digest(selection) == selection_sha256
        and selection.keys()
        == {
            "schema",
            "reviewer_sha256",
            "old_best_evidence_sha256",
            "captures",
            "remaining_card_ns",
            "reprofile_s",
            "cohort_sha256",
        }
        and selection["schema"] == "switch-ascend-calibration-selection/v1"
        and bound_sha(selection["reviewer_sha256"])
        and bound_sha(selection["cohort_sha256"])
        and len(results) == len(selection["captures"])
        and 3 <= len(results) <= 131,
        "different calibration selection",
    )
    incumbent = quote.verify_incumbent(
        old_original, expected_sha256=selection["old_best_evidence_sha256"]
    )
    quotes = dict(candidates=[])
    leases = set()
    grants = set()
    native = review._image(image, archive_sha256)
    target = None
    for result, expected in zip(results, selection["captures"]):
        c = result["contract"]
        name = c["name"]
        require(
            expected.keys() == {"contract_sha256", "result_sha256"}
            and c["cohort_sha256"] == selection["cohort_sha256"]
            and c["case_sha256"] == digest(case)
            and c["old_sha256"] == digest(old)
            and c["image_sha256"] == digest(image)
            and c["archive_sha256"] == archive_sha256
            and c["arm"]["hardware_sha256"] == hardware_sha256
            and all(
                script_id("switch_" + k + ".py") == v
                for k, v in c["scripts"].items()
                if k in SCRIPTS
            )
            and set(c["scripts"]) == set(SCRIPTS),
            "different calibration lineage",
        )
        batches = rates(
            result,
            expected_sha256=expected["result_sha256"],
            expected_contract_sha256=expected["contract_sha256"],
        )
        sample = result["lease"]["lease_sha256"]
        allocation = result["settlement"]["allocation_sha256"]
        require(
            sample not in leases and allocation not in grants, "repeated calibration allocation"
        )
        leases.add(sample)
        grants.add(allocation)
        role = prep.ROLES[name]
        ref = case["checkpoints"][prep.SIDES[role]]
        profile = old if role == "old" else case
        candidate = name == "new_optimized"
        config = c["source_config"] if candidate else profile["baseline"]
        effective, cfg = prep._layout({role: profile, "configs": {name: config}}, name)
        chunk = effective.get("chunked_prefill", True)
        runtime_pin = (
            host.candidate_identity(image, archive_sha256, cfg, chunk, patch_sha256)
            if candidate
            else native
        )
        require(
            c["checkpoint"] == ref
            and c["arm"]["model_sha256"] == ref["weights_sha256"]
            and c["arm"]["tokenizer_sha256"] == ref["tokenizer_bundle_sha256"]
            and c["arm"]["runtime_sha256"] == runtime_pin
            and c["config"] == cfg
            and c["chunked_prefill"] is chunk
            and c["patch_sha256"] == (patch_sha256 if candidate else None),
            "calibration runtime or profile drift",
        )
        if role == "new":
            current = digest([c["slots"], c["output_limits"], c["stop_ids"]])
            if target is None:
                target = current
            require(target == current, "unpaired target calibration inputs")
        if candidate:
            quotes["candidates"].append(dict(config=deepcopy(config), batches=batches))
        else:
            require(name not in quotes, "duplicate calibration control")
            quotes[name] = batches
    require(
        quotes.keys() == {"old_best", "new_native", "candidates"} and quotes["candidates"],
        "need both calibration controls and treatments",
    )
    new = deepcopy(case)
    new["price"] = _screen_price(
        [quotes["new_native"], *[r["batches"] for r in quotes["candidates"]]],
        selection["remaining_card_ns"],
        selection["reprofile_s"],
    )
    review_body = review.draft(
        new,
        catalog,
        old=old,
        image=image,
        archive_sha256=archive_sha256,
        hardware_sha256=hardware_sha256,
        old_best_evidence_sha256=incumbent,
        quotes=quotes,
        patch_sha256=patch_sha256,
    )
    return dict(
        status="draft",
        case=new,
        review=review_body,
        draft_sha256=digest(review_body),
        selection_sha256=selection_sha256,
        device_requested=False,
        performance_measured=False,
        quality_evidence=False,
        deployment_permitted=False,
    )

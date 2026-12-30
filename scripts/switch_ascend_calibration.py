"""Short, metered four-width calibration before any fixed benchmark quote exists."""

from copy import deepcopy
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import switch_ascend_calibration_capture as capture
import switch_ascend_host as host
import switch_ascend_profile_batch as batch
import switch_ascend_quote as quote
import switch_ascend_references as refs
import switch_ascend_review as review
import switch_ascend_screen_check as screen_check
from switch_ascend_lease import Meter, _flush, _private, _publish
import switch_rank_runtime as runtime
import switch_rewrite_preflight as prep
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

SCHEMA = "switch-ascend-calibration/v1"
PURPOSE = "quote_calibration"
WIDTHS = refs.dataset.WIDTHS
SCRIPTS = (
    "space",
    "traffic",
    "rewrite_capacity",
    "ascend_calibration",
    "ascend_calibration_capture",
    "ascend_profile_batch",
    "profile_chunks",
    "ascend_screen_check",
    "ascend_quote",
    "ascend_incumbent",
    "ascend_review",
    "ascend_references",
    "rewrite_capture",
    "rewrite_execution",
    "rewrite_timing",
    "rewrite_engine",
    "rank_runtime",
)


def _target_slots(case, slots, limits):
    """The screen quote counts the target tokenizer's full requests, including late arrivals."""
    loads = case["workloads"]
    require(
        tuple(map(len, slots)) == WIDTHS
        and digest(limits) == digest([w["output_tokens"] for w in loads])
        and all(
            type(s["input_tokens"]) is int and s["input_tokens"] == w["input_tokens"]
            for w, group in zip(loads, slots)
            for s in group
        ),
        "different target arrival tokens or limits in calibration",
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
    coordinated_dp=False,
    old_original=None,
    old_best_evidence_sha256=None,
    patch_sha256=None,
    timeout_s=120,
):
    """Freeze a single model and configuration. No prices or performance data required."""
    return _contract(
        root,
        cohort,
        name=name,
        old=old,
        image=image,
        archive_sha256=archive_sha256,
        hardware_sha256=hardware_sha256,
        expected_cohort_sha256=expected_cohort_sha256,
        config=config,
        coordinated_dp=coordinated_dp,
        old_original=old_original,
        old_best_evidence_sha256=old_best_evidence_sha256,
        patch_sha256=patch_sha256,
        timeout_s=timeout_s,
    )


def _contract(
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
    coordinated_dp=False,
    old_original=None,
    old_best_evidence_sha256=None,
    patch_sha256=None,
    timeout_s=120,
    inventory=None,
):
    """Share one in-flight inventory for offline quotes. The launch always reopens the root."""
    require(
        name in prep.ROLES
        and bound_sha(expected_cohort_sha256)
        and digest(cohort) == expected_cohort_sha256
        and type(timeout_s) is int
        and 1 <= timeout_s <= 600,
        "invalid calibration target, cohort or timeout",
    )
    case = cohort["case"]
    trace = review.screen_roles(case, old)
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
    args = host.launch.engine_args(root, settings, chunk, devices)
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
    review.require_framework(image, case, old)
    require(type(coordinated_dp) is bool, "ambiguous calibration replica switch")
    selected = name == "old_best" and review.coordinated_old(old, image)
    if review.target_mode(case, image, patch_sha256) and candidate:
        require(coordinated_dp is (settings["dp"] > 1), "different target calibration mode")
        review.paired_layout(settings)
    if "control_study" in case:
        require(
            role == "new" and coordinated_dp is (candidate and case.get("coordinated_dp", False)),
            "different source calibration replica mode",
        )
    else:
        require("coordinated_dp" not in case, "unexpected target replica mode")
    if selected:
        require(
            coordinated_dp and old_original is not None, "missing old-best replica authorization"
        )
        quote.verify_incumbent(
            old_original,
            expected_sha256=old_best_evidence_sha256,
            old=old,
            case=case,
            image=image,
            archive_sha256=archive_sha256,
            hardware_sha256=hardware_sha256,
        )
    else:
        require(
            old_original is None and old_best_evidence_sha256 is None, "unexpected source proof"
        )
    if coordinated_dp:
        require(
            (candidate or selected)
            and settings["dp"] > 1
            and profile["model"]["architecture"] == "qwen3_5"
            and image["versions"]["vllm_ascend"] == "0.30.0",
            "unsupported coordinated calibration",
        )
        args = dict(args, data_parallel_size=1)
    if profile["model"]["architecture"] == "qwen3_5":
        require(not host.launch.sync_issues(args), "unsupported synchronous calibration")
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
    info = refs.checkpoint.inventory(root) if inventory is None else inventory
    require(
        refs.checkpoint.pin(info, ref["name"], ref["revision"]) == ref
        and info["config_sha256"] == profile["model"]["config_sha256"]
        and settings["max_model_len"] <= info["max_position_embeddings"],
        "different calibration checkpoint or position limit",
    )
    screen_check.encode(root, profile, ref, side, cohort, slots, settings, caps)
    if trace is not None and role == "new":
        _target_slots(case, slots, caps)
    # The coordinated capture verifies these exact ordered slots on every rank.
    routed = coordinated_dp and prep.capacity.routed(profile, name)
    capacity = screen_check.estimate(
        profile, settings, chunk, slots, caps, routed_dp=settings["dp"] if routed else None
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
        coordinated_dp=coordinated_dp,
        **({"old_best_evidence_sha256": old_best_evidence_sha256} if selected else {}),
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


def _operation(contract, grant_sha256, patch_state=None):
    op = dict(action=PURPOSE, contract=contract, grant_sha256=grant_sha256)
    if patch_state is not None:
        op["patch_state_sha256"] = patch_state[1]
    return op


def _request(contract, patch_state):
    request = dict(contract_sha256=digest(contract))
    if patch_state is not None:
        request["patch_state_sha256"] = patch_state[1]
    return request


def _sample(meter, folder, contract, prompts, factory, *, approval_sha256=None, patch_state=None):
    """Quarantine an incomplete run, retaining the release journal separately."""
    require(
        not meter.state["closed"]
        and (meter.grant["scope"] == "cpu_test" or contract["capacity"]["feasible"] is True)
        and meter.head is None
        and (
            meter.grant["scope"] == "cpu_test"
            or (
                (contract["patch_sha256"] is None) == (patch_state is None)
                and approval_sha256 == digest(_operation(contract, meter.pin, patch_state))
            )
        )
        and not meter.report()["pending"]
        and digest(contract) == meter.grant["review_sha256"]
        and contract["arm"]["devices"] == len(meter.grant["resources"])
        and contract["arm"]["hardware_sha256"] == meter.grant["hardware_sha256"],
        "unreviewed or previously used calibration allocation",
    )
    try:
        sample = meter.begin(PURPOSE, _request(contract, patch_state))
        require(
            meter.head is None and not meter.state["closed"], "concurrent calibration settlement"
        )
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
    result = dict(
        contract=contract,
        original=raw,
        proof_sha256=proof,
        lease=lease,
        settlement=bill,
        grant=deepcopy(meter.grant),
        owner=deepcopy(meter.state["closed"][0]["owner"]),
        approval_sha256=approval_sha256,
    )
    if patch_state is not None:
        result["patch_state"] = patch_state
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


def _settlement(result):
    """Rebuild the one-entry private journal from the metered approval and capture."""
    from switch_ascend_lease import _check

    grant = result.get("grant")
    owner = result.get("owner")
    require(
        type(grant) is dict and type(owner) is dict, "need original calibration grant and owner"
    )
    pin = digest(grant)
    _check(grant, pin)
    contract, lease, bill = (result[k] for k in ("contract", "lease", "settlement"))
    if contract.get("coordinated_dp"):
        raw = result["original"]
        host.replica_probe.verify_binding(raw["replicas"], raw["start"], grant["resources"])
    proof = digest(result["original"])
    pair = result.get("patch_state")
    if contract["patch_sha256"] is not None and grant["scope"] == "ascend":
        from switch_patch_evidence import parent_check

        parent_check(
            pair,
            grant=grant,
            clock_sha256=bill["clock_sha256"],
            start_ns=lease["start_ns"],
            runtime_sha256=contract["arm"]["runtime_sha256"],
            patch_sha256=contract["patch_sha256"],
        )
        reviewed = pair[0]["contract"]
        require(
            reviewed["ticket"]["case"]["checkpoints"]["target"] == contract["checkpoint"]
            and reviewed["settings"]
            == dict(contract["config"], chunked_prefill=contract["chunked_prefill"])
            and reviewed["image_sha256"] == contract["image_sha256"]
            and reviewed["archive_sha256"] == contract["archive_sha256"],
            "different patch calibration inputs",
        )
    else:
        require(pair is None, "unexpected patch-state proof")
    require(
        grant["scope"] == bill["scope"]
        and grant["review_sha256"] == digest(contract)
        and grant["allocation_sha256"] == bill["allocation_sha256"]
        and result.get("approval_sha256") == digest(_operation(contract, pin, pair))
        and owner["grant_sha256"] == pin
        and owner["request_sha256"] == digest(_request(contract, pair))
        and owner["purpose"] == PURPOSE
        and owner["start_ns"] == lease["start_ns"]
        and digest(owner) == lease["lease_sha256"],
        "different calibration authorization or owner",
    )
    closed = dict(purpose=PURPOSE, owner=owner, proof_sha256=proof, lease=lease)
    state = dict(closed=[closed], sections=[])
    head = digest(dict(previous=None, grant=pin, clock=bill["clock_sha256"], state=state))
    require(
        head == bill["head_sha256"]
        and all(type(lease[k]) is int and lease[k] > 0 for k in ("start_ns", "end_ns", "devices"))
        and type(bill["settled_card_ns"]) is int
        and 0 < bill["settled_card_ns"] <= grant["limit_ns"]
        and lease["devices"] == len(grant["resources"])
        and lease["hardware_sha256"] == grant["hardware_sha256"]
        and bound_sha(lease["clock_sha256"]),
        "different calibration journal or allowance",
    )
    require(
        result["proof_sha256"] == proof
        and lease["release_sha256"] == digest([lease["lease_sha256"], proof, lease["end_ns"]])
        and lease["devices"] == contract["arm"]["devices"]
        and lease["hardware_sha256"] == contract["arm"]["hardware_sha256"]
        and lease["clock_sha256"] == bill["clock_sha256"]
        and type(bill["settlements"]) is int
        and bill["settlements"] == 1
        and bill["pending"] is False
        and bill["overrun_card_ns"] == 0
        and bill["by_purpose_card_ns"] == {PURPOSE: bill["settled_card_ns"]}
        and bill["settled_card_ns"] == (lease["end_ns"] - lease["start_ns"]) * lease["devices"],
        "incomplete calibration settlement",
    )


def check_allocations(results, *, grant=None, clock_sha256=None):
    """Compare already verified samples on the same ordered resources and boot clock."""
    samples = list(results)
    require(samples, "missing calibration results")
    reference = samples[0]["grant"] if grant is None else grant
    clock = samples[0]["lease"]["clock_sha256"] if clock_sha256 is None else clock_sha256
    allocations = set() if grant is None else {grant["allocation_sha256"]}
    leases = set()
    approvals = set()
    intervals = []
    total = 0
    for row in sorted(samples, key=lambda r: r["lease"]["start_ns"]):
        source, lease = row["grant"], row["lease"]
        if "patch_state" in row:
            proof = row["patch_state"][0]
            extra = proof["grant"]["allocation_sha256"]
            require(extra not in allocations, "repeated patch-state allocation")
            allocations.add(extra)
            for record in proof["closed"]:
                prior = record["lease"]
                require(prior["lease_sha256"] not in leases, "repeated patch lease")
                leases.add(prior["lease_sha256"])
                intervals.append((prior["start_ns"], prior["end_ns"]))
            total += proof["settlement"]["settled_card_ns"]
        allocation = row["settlement"]["allocation_sha256"]
        require(
            allocation not in allocations
            and lease["lease_sha256"] not in leases
            and row["approval_sha256"] not in approvals,
            "repeated calibration allocation or approval",
        )
        allocations.add(allocation)
        leases.add(lease["lease_sha256"])
        approvals.add(row["approval_sha256"])
        require(
            source["resources"] == reference["resources"]
            and source["hardware_sha256"] == reference["hardware_sha256"]
            and lease["clock_sha256"] == clock
            and 0 <= lease["start_ns"] < lease["end_ns"],
            "different resources, boot clock or overlapping calibration leases",
        )
        intervals.append((lease["start_ns"], lease["end_ns"]))
        total += row["settlement"]["settled_card_ns"]
    intervals.sort()
    require(
        all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])),
        "overlapping calibration leases",
    )
    return total


def rates(result, *, expected_sha256, expected_contract_sha256):
    """Only a separately reviewed, settled Ascend run can provide planning inputs."""
    require(digest(result) == expected_sha256, "changed calibration result")
    contract, raw, lease, bill = (
        result[k] for k in ("contract", "original", "lease", "settlement")
    )
    require(bill["scope"] == "ascend", "need Ascend calibration receipts")
    _settlement(result)
    require(
        digest(contract) == expected_contract_sha256
        and contract["capacity"]["feasible"] is True
        and contract["schema"] == SCHEMA
        and contract["purpose"] == PURPOSE,
        "different or infeasible calibration contract",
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
    coordinated_dp=False,
    old_original=None,
    old_best_evidence_sha256=None,
    patch=None,
    patch_sha256=None,
    patch_state=None,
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
    root = Path(root).absolute()
    folder = Path(folder).absolute()
    shared = Path(shared).absolute()
    require(
        root.resolve() == root
        and all(
            path.resolve() == path
            and root not in (path, *path.parents)
            and refs.dataset.ROOT not in (path, *path.parents)
            for path in (folder, shared)
        ),
        "need separate private calibration storage",
    )
    meter = Meter(shared, grant=grant, grant_sha256=grant_sha256)
    meter.guard()
    physical, visible = os.getenv("ASCEND_VISIBLE_DEVICES"), os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    count = host._mapping(physical, visible, meter.grant)
    image = host.launch.audit_image("/", release)
    host.delivery.verify(archive, expected_sha256=archive_sha256, scripts=Path(__file__).parent)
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
        coordinated_dp=coordinated_dp,
        old_original=old_original,
        old_best_evidence_sha256=old_best_evidence_sha256,
        patch_sha256=patch_sha256,
        timeout_s=timeout_s,
    )
    require(
        digest(contract) == meter.grant["review_sha256"] and contract["arm"]["devices"] == count,
        "unreviewed calibration contract",
    )
    require(contract["capacity"]["feasible"] is True, "infeasible calibration layout or memory")
    require((patch is None) == (patch_state is None), "patch-state proof required only for a patch")
    if patch is not None:
        from switch_patch_evidence import admit

        patch_state = deepcopy(patch_state)
        admit(
            patch_state,
            parent=meter,
            target=root,
            case=cohort["case"],
            config=contract["config"],
            chunked_prefill=contract["chunked_prefill"],
            patch_sha256=patch_sha256,
            image=image,
            archive_sha256=archive_sha256,
            physical=physical,
            visible=visible,
        )
    operation = _operation(contract, grant_sha256, patch_state)
    approval = approve(deepcopy(operation))
    require(approval == digest(operation), "independent calibration denied")
    meter.guard()
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    _private(folder)
    role = prep.ROLES[name]
    cfg, chunk = contract["config"], contract["chunked_prefill"]
    profiles = {role: dict(chunked_prefill=chunk), "configs": {name: cfg}}
    if coordinated_dp:
        profiles[role]["coordinated_dp"] = True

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
            coordinated_dp=coordinated_dp,
        )

    def audit(row):
        host.cycle._record(folder / (digest(row) + ".json"), row)

    controller = SimpleNamespace(
        replica_evidence={},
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
    return _sample(
        meter,
        folder,
        contract,
        cohort["prompts"],
        factory,
        approval_sha256=approval,
        patch_state=patch_state,
    )


def _screen_price(costs, remaining_card_ns, reprofile_s):
    # The quoted rates are planning bounds, not a transfer of an earlier allocation.
    # switch_traffic.quote charges a mixed trace once per arm, including the last
    # arrival offset, warmup and repeats. Keep that offset out of lifecycle setup.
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
    profile_plan=None,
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
    trace = review.screen_roles(case, old)
    incumbent = quote.verify_incumbent(
        old_original,
        expected_sha256=selection["old_best_evidence_sha256"],
        case=case,
        old=old,
        image=image,
        archive_sha256=archive_sha256,
        hardware_sha256=hardware_sha256,
    )
    quotes = dict(candidates=[])
    leases = set()
    grants = set()
    native = review._image(image, archive_sha256)
    coordinated_old = review.coordinated_old(old, image)
    target_replicas = review.target_mode(case, image, patch_sha256)
    target = None
    for result, expected in zip(results, selection["captures"]):
        c = result["contract"]
        name = c["name"]
        selected = name == "old_best" and coordinated_old
        multi = target_replicas and name == "new_optimized" and c["config"]["dp"] > 1
        require(
            expected.keys() == {"contract_sha256", "result_sha256"}
            and c.get("coordinated_dp", False) is (selected or multi)
            and (
                c.get("old_best_evidence_sha256") == incumbent
                if selected
                else "old_best_evidence_sha256" not in c
            )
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
            if trace is not None:
                _target_slots(case, c["slots"], c["output_limits"])
            current = digest([c["slots"], c["output_limits"], c["stop_ids"]])
            if target is None:
                target = current
            require(target == current, "unpaired target calibration inputs")
        if candidate:
            quotes["candidates"].append(dict(config=deepcopy(config), batches=batches))
        else:
            require(name not in quotes, "duplicate calibration control")
            quotes[name] = batches
    check_allocations(results)
    require(
        quotes.keys() == {"old_best", "new_native", "candidates"} and quotes["candidates"],
        "need both calibration controls and treatments",
    )
    new = deepcopy(case)
    if profile_plan is not None:
        expected = batch.from_contracts(case, [r["contract"] for r in results])
        require(digest(profile_plan) == digest(expected), "changed profile calibration plan")
        new[batch.PIN] = digest(expected)
        new[batch.PROMPTS] = digest(batch.manifest(expected))
    new["price"] = _screen_price(
        [quotes["new_native"], *[r["batches"] for r in quotes["candidates"]]],
        selection["remaining_card_ns"],
        selection["reprofile_s"],
    )
    review_body = review._draft(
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
    extra = {}
    if patch_sha256 is not None:
        extra["delivery_draft"] = dict(
            schema="switch-cycle-patch/v2",
            review_sha256=digest(review_body),
            native_runtime_sha256=native,
            patch_sha256=patch_sha256,
            candidates={
                row["contract"]["arm"]["runtime_sha256"]: dict(
                    config_sha256=digest(row["contract"]["source_config"]),
                    patch_state_sha256=row["patch_state"][1],
                )
                for row in results
                if row["contract"]["name"] == "new_optimized"
            },
        )
    return dict(
        status="draft",
        **extra,
        **({"profile_plan": expected} if profile_plan is not None else {}),
        case=new,
        review=review_body,
        draft_sha256=digest(review_body),
        selection_sha256=selection_sha256,
        incumbent_script_sha256=script_id("switch_ascend_incumbent.py"),
        device_requested=False,
        performance_measured=False,
        quality_evidence=False,
        deployment_permitted=False,
    )

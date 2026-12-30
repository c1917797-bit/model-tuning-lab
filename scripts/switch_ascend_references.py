"""Metered, deterministic native reference capture before service review and search.

No launcher is called by prepare() or bind(). The Linux caller owns the scheduler
and the external deadline. Reference IDs are never business labels or timing data.
"""

from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import sys
import time

import switch_ascend_host as host
import switch_ascend_cohort as groups
import switch_ascend_cohort_source as source
import switch_ascend_review as review
import switch_ascend_screen as screening
import switch_ascend_screen_source as public_source
import switch_ascend_templates as templates
import switch_checkpoint as checkpoint
import switch_joint_evidence as evidence
import switch_rewrite_dataset as dataset
import switch_rewrite_vllm as streaming
from switch_ascend_lease import Meter, _private, _publish, _flush
from switch_memory import require_service_data
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

SCHEMA = "switch-native-references/v1"


def _slots(cohort, *, expected_screen_sha256=None):
    case, texts, slots = (cohort[k] for k in ("case", "prompts", "slots"))
    require(
        cohort["schema"] == "switch-ascend-cohort/v1"
        and cohort["case_sha256"] == digest(case)
        and bound_sha(cohort["source_sha256"]),
        "changed screening cohort",
    )
    demand, _, traffic = groups._demand(case, False)
    require(len(slots) == len(texts) == len(traffic), "missing screening class")
    held_out = set(dataset.corpus().values())
    pins, keys = {}, set()
    for i, (row, group, prompts) in enumerate(zip(traffic, slots, texts)):
        w = case["workloads"][i]
        require(
            type(group) is list
            and type(prompts) is list
            and len(group) == len(prompts) == row["concurrency"]
            and type(w["input_tokens"]) is int
            and w["input_tokens"] > 0
            and type(w["output_tokens"]) is int
            and w["output_tokens"] >= 2,
            "incomplete reference cohort",
        )
        for item, prompt in zip(group, prompts):
            require(
                item.keys() == {"id", "prompt_sha256", "input_ids_sha256"}
                and type(item["id"]) in (int, str)
                and str(item["id"]).strip()
                and item["id"] not in keys
                and type(prompt) is str
                and prompt
                and prompt not in held_out
                and item["prompt_sha256"] == sha256(prompt.encode()).hexdigest()
                and bound_sha(item["input_ids_sha256"])
                and item["prompt_sha256"] not in pins,
                "held-out, repeated or altered screening input",
            )
            keys.add(item["id"])
            pins[item["prompt_sha256"]] = item["input_ids_sha256"]
    require(
        pins == cohort["input_pins"] and len(pins) == sum(demand.values()),
        "inconsistent cohort input pins",
    )
    if (
        "screen_source" in cohort
        or expected_screen_sha256 is not None
        or any(str(key).startswith(public_source.ID_PREFIX) for key in keys)
    ):
        public_source.verify(cohort, expected_screen_sha256=expected_screen_sha256)
    return deepcopy(slots)


def check_case(target, case):
    """Validate native reference settings without reading weights or launching a host."""
    require_service_data(case)
    require(
        type(case) is dict
        and all(type(case.get(k)) is dict for k in ("hardware", "baseline", "model", "checkpoints"))
        and type(case["hardware"].get("devices")) is int
        and type(case["checkpoints"].get("target")) is dict,
        "need the full native reference case with hardware, baseline, model and checkpoints",
    )
    pin = case["checkpoints"]["target"]
    require(
        all(type(pin.get(k)) is str and pin[k].strip() for k in ("name", "revision"))
        and all(
            bound_sha(pin.get(k))
            for k in ("weights_sha256", "manifest_sha256", "tokenizer_bundle_sha256")
        )
        and pin["name"] == case["model"].get("name")
        and bound_sha(case["model"].get("config_sha256")),
        "missing target checkpoint or model identity",
    )
    cfg = deepcopy(case["baseline"])
    require("chunked_prefill" not in cfg, "chunking must be a top-level case setting")
    chunked = case.get("chunked_prefill", True)
    try:
        devices = cfg["dp"] * cfg["pp"] * cfg["tp"]
        host.launch.engine_args(target, cfg, chunked, devices)
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete native reference baseline") from exc
    require(
        not cfg["prefix_cache"] and not cfg["mtp"] and devices <= case["hardware"]["devices"],
        "need a fitting uncached non-speculative native reference configuration",
    )
    return cfg, chunked, devices


def prepare(
    target,
    cohort,
    *,
    image,
    archive_sha256,
    hardware_sha256,
    timeout_s=300,
    expected_screen_sha256=None,
):
    """Build the immutable input before issuing a separate native-reference grant."""
    case = cohort["case"]
    cfg, chunked, devices = check_case(target, case)
    slots = _slots(cohort, expected_screen_sha256=expected_screen_sha256)
    require(
        type(timeout_s) is int
        and 1 <= timeout_s <= 600
        and bound_sha(hardware_sha256)
        and hardware_sha256 != digest(["unbound", case["hardware"]]),
        "invalid deadline or hardware identity",
    )
    native = review._image(image, archive_sha256)
    require(
        all(
            w["input_tokens"] + w["output_tokens"] <= cfg["max_model_len"]
            for w in case["workloads"]
        ),
        "need a fitting uncached non-speculative native reference configuration",
    )
    original = case["checkpoints"]["target"]
    root = Path(target).absolute()
    info = checkpoint.inventory(root)
    require(
        checkpoint.pin(info, original["name"], original["revision"]) == original
        and info["config_sha256"] == case["model"]["config_sha256"]
        and case["model"]["name"] == original["name"]
        and cfg["max_model_len"] <= info["max_position_embeddings"],
        "different reference checkpoint or context",
    )
    meta = templates.inspect_model(root)
    encoder, token_pin, _, _ = source._encoder(root, case, None)
    require(token_pin == cohort["tokenizer"], "changed tokenizer for native references")
    for i, group in enumerate(slots):
        for slot, prompt in zip(group, cohort["prompts"][i]):
            encoded = encoder.encode(prompt, add_special_tokens=False)
            ids = encoded.ids
            require(
                len(ids) == case["workloads"][i]["input_tokens"]
                and not encoded.overflowing
                and all(encoded.attention_mask)
                and not any(encoded.special_tokens_mask)
                and encoder.decode(ids, skip_special_tokens=False) == prompt
                and digest(ids) == slot["input_ids_sha256"],
                "target input ID or length drift",
            )
    contract = dict(
        schema=SCHEMA,
        source_sha256=cohort["source_sha256"],
        tokenizer=token_pin,
        purpose="screening_reference",
        case_sha256=digest(case),
        target=deepcopy(original),
        hardware_sha256=hardware_sha256,
        runtime_sha256=native,
        image_sha256=digest(image),
        archive_sha256=archive_sha256,
        scripts={
            name: script_id("switch_" + name + ".py")
            for name in (
                "ascend_references",
                "ascend_cohort",
                "rewrite_vllm",
                "joint_evidence",
                "checkpoint",
                "large_tokens",
            )
        },
        slots=slots,
        settings=cfg,
        chunked_prefill=chunked,
        devices=devices,
        stop_ids=meta["stop_ids"],
        vocab_size=info["vocab_size"],
        output_limits=[w["output_tokens"] for w in case["workloads"]],
        timeout_s=timeout_s,
        repetitions=2,
        seed=0,
        temperature=0,
        ignore_eos=False,
    )
    if expected_screen_sha256 is not None:
        contract["screen_cohort_sha256"] = expected_screen_sha256
        contract["scripts"]["ascend_screen_source"] = script_id("switch_ascend_screen_source.py")
    return contract


def _generate(engine, contract, prompts, sample, guard):
    """Use the benchmark's synchronous adapter, including its cumulative stream checks."""
    generate = streaming.bind(
        engine,
        engine.sampling_factory,
        encode=engine.encode,
        sample_sha256=sample,
        stop_ids=contract["stop_ids"],
    )
    rounds = []
    for n in range(contract["repetitions"]):
        groups = []
        for i, slots in enumerate(contract["slots"]):
            guard()
            cap = contract["output_limits"][i]
            opts = dict(
                request_sha256=tuple(digest([sample, n, i, r]) for r in slots),
                max_tokens=cap,
                temperature=0,
                seed=0,
                ignore_eos=False,
            )
            rows = [dict(token_ids=[]) for _ in slots]
            deadline = time.perf_counter_ns() + contract["timeout_s"] * 10**9
            for event in generate(tuple(prompts[i]), opts, deadline):
                index = event["index"]
                row, slot = rows[index], slots[index]
                if "token_id" in event:
                    row["token_ids"].append(event["token_id"])
                    continue
                require(
                    event["prompt_sha256"] == slot["prompt_sha256"]
                    and digest(event["input_ids"]) == slot["input_ids_sha256"]
                    and event["empty"] is False,
                    "live native reference input or empty output",
                )
                row.update(finish=event["finish"], input_ids_sha256=digest(event["input_ids"]))
            groups.append(rows)
        rounds.append(groups)
    return rounds


def _reduce(contract, rounds):
    require(
        len(rounds) == contract["repetitions"] == 2
        and digest(rounds[0]) == digest(rounds[1])
        and len(rounds[0]) == len(contract["slots"]),
        "missing or nondeterministic native reference rounds",
    )
    refs = []
    for slots, rows, cap in zip(contract["slots"], rounds[0], contract["output_limits"]):
        require(len(slots) == len(rows), "incomplete native reference group")
        group = []
        for slot, row in zip(slots, rows):
            ids = streaming._ids(row["token_ids"])
            require(
                row["input_ids_sha256"] == slot["input_ids_sha256"]
                and 2 <= len(ids) <= cap
                and all(t < contract["vocab_size"] for t in ids)
                and not set(contract["stop_ids"]).intersection(ids[:-1])
                and (
                    (row["finish"] == "stop" and ids[-1] in contract["stop_ids"])
                    or (row["finish"] == "length" and len(ids) == cap)
                ),
                "invalid native reference tokens or termination",
            )
            group.append(
                dict(id=slot["id"], prompt_sha256=slot["prompt_sha256"], answer_sha256=digest(ids))
            )
        evidence.check_reference(group, dict(batch=len(group)), digest(group))
        refs.append(group)
    require(len(set(map(digest, refs))) == len(refs), "duplicate target groups")
    return refs


def _inspect(engine, image, contract, sample):
    ranks = host.probe.inspect_workers(
        engine,
        sample_sha256=sample,
        worker_pins=image["worker_pins"],
        timeout_s=contract["timeout_s"],
    )
    host._ranks(
        ranks,
        dict(contract["settings"], chunked_prefill=contract["chunked_prefill"]),
        contract["devices"],
    )
    require(all(r["patch_sha256"] is None for r in ranks), "modified native reference worker")
    return dict(process=engine.verify(), ranks=ranks)


def _capture(meter, folder, contract, cohort, image, launch):
    """Persist private originals and reconcile the lease even for rejected outputs."""
    request = dict(action="native_reference", contract_sha256=digest(contract))
    require(
        not meter.state["closed"] and not meter.report()["pending"], "used reference allocation"
    )
    try:
        sample = meter.begin("native_reference", request)
        raw = dict(
            contract_sha256=digest(contract), sample_sha256=sample, clock_sha256=meter.clock_sha256
        )
        require(not meter.state["closed"], "concurrent reference settlement")
        engine = launch()
        try:
            raw["before"] = _inspect(engine, image, contract, sample)
            raw["rounds"] = _generate(engine, contract, cohort["prompts"], sample, meter.guard)
            raw["after"] = _inspect(engine, image, contract, sample)
            require(
                raw["before"]["process"] == raw["after"]["process"]
                and [r["state_sha256"] for r in raw["before"]["ranks"]]
                == [r["state_sha256"] for r in raw["after"]["ranks"]],
                "native worker state changed",
            )
            meter.guard()
            references = _reduce(contract, raw["rounds"])
        except BaseException as exc:
            raw["failure"] = type(exc).__name__
            raise
        finally:
            require(engine.close() is True, "native engine not released")
            raw["released"] = True
            proof = _publish(folder, 0, raw)
            _flush(folder)
            lease = meter.finish(proof)
    except BaseException:
        meter.abort()
        raise
    bill = meter.assert_released()
    return dict(
        contract=contract,
        original=raw,
        proof_sha256=proof,
        lease=lease,
        settlement=bill,
        references=references,
        target_references=list(map(digest, references)),
        business_quality_established=False,
        performance_measured=False,
        deployment_permitted=False,
    )


def run(
    target,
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
    timeout_s=300,
    expected_screen_sha256=None,
):
    """Call only from an authorized Linux supervisor under an __main__ guard."""
    require(
        sys.platform == "linux" and grant["scope"] == "ascend" and callable(approve),
        "independent Linux authorization required",
    )
    cohort = deepcopy(cohort)
    meter = Meter(shared, grant=grant, grant_sha256=grant_sha256)
    meter.guard()
    physical, visible = os.getenv("ASCEND_VISIBLE_DEVICES"), os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    count = host._mapping(physical, visible, grant)
    image = host.launch.audit_image("/", release)
    host.delivery.verify(archive, expected_sha256=archive_sha256, scripts=Path(__file__).parent)
    root = Path(target).absolute()
    snap = host._snapshot(root)
    contract = prepare(
        root,
        cohort,
        image=image,
        archive_sha256=archive_sha256,
        hardware_sha256=grant["hardware_sha256"],
        timeout_s=timeout_s,
        expected_screen_sha256=expected_screen_sha256,
    )
    require(
        count == contract["devices"] and digest(contract) == grant["review_sha256"],
        "unreviewed native reference plan",
    )
    operation = dict(
        action="native_reference", contract=deepcopy(contract), grant_sha256=grant_sha256
    )
    require(approve(deepcopy(operation)) == digest(operation), "native reference denied")
    folder = Path(folder).absolute()
    require(
        root not in (folder, *folder.parents) and folder.resolve() == folder,
        "use an independent private reference directory",
    )
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    _private(folder)

    def launch():
        require(host._snapshot(root) == snap, "reference model changed after review")
        opts = host.launch.engine_args(
            root, contract["settings"], contract["chunked_prefill"], count
        )
        return host._launch(
            meter,
            root=root,
            options=opts,
            image=image,
            physical=physical,
            visible=visible,
            stops=contract["stop_ids"],
            timeout=timeout_s,
        )

    result = _capture(meter, folder, contract, cohort, image, launch)
    pin = _publish(folder, 1, result)
    _flush(folder)
    return result, pin


def bind(catalog, cohort, result, *, expected_sha256):
    """Verify the independently retained capture digest and return fresh catalog and rows."""
    require(digest(result) == expected_sha256, "changed native reference capture")
    raw = result["original"]
    contract = result["contract"]
    bill = result["settlement"]
    require(bill["scope"] == "ascend", "only authorized Ascend references may be bound")
    lease = result["lease"]
    case = cohort["case"]
    require(
        contract["schema"] == SCHEMA
        and contract["purpose"] == "screening_reference"
        and contract["case_sha256"] == digest(case)
        and contract["source_sha256"] == cohort["source_sha256"]
        and contract["tokenizer"] == cohort["tokenizer"]
        and contract["target"] == case["checkpoints"]["target"]
        and contract["slots"]
        == _slots(cohort, expected_screen_sha256=contract.get("screen_cohort_sha256"))
        and digest(case["checkpoints"]) == catalog["checkpoints_sha256"]
        and raw["contract_sha256"] == digest(contract)
        and raw["released"] is True
        and "failure" not in raw
        and digest(raw) == result["proof_sha256"]
        and lease["lease_sha256"] == raw["sample_sha256"]
        and lease["hardware_sha256"] == contract["hardware_sha256"]
        and lease["clock_sha256"] == bill["clock_sha256"] == raw["clock_sha256"]
        and lease["devices"] == contract["devices"]
        and bill["settlements"] == 1
        and not bill["pending"]
        and not bill["overrun_card_ns"]
        and bill["by_purpose_card_ns"] == {"native_reference": bill["settled_card_ns"]}
        and bill["settled_card_ns"] == (lease["end_ns"] - lease["start_ns"]) * lease["devices"] > 0
        and lease["release_sha256"] == digest([raw["sample_sha256"], digest(raw), lease["end_ns"]]),
        "unreconciled or different native capture",
    )
    refs = _reduce(contract, raw["rounds"])
    pins = list(map(digest, refs))
    require(
        refs == result["references"]
        and pins == result["target_references"]
        and catalog.get("target_references", pins) == pins,
        "changed or conflicting references",
    )
    screening._inputs(case, refs, cohort["prompts"])
    return dict(deepcopy(catalog), target_references=pins), refs

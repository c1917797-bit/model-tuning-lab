"""Build an unapproved, offline switch-large-dispatch/v1 review from explicit local inputs."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import switch_ascend_delivery as delivery
import switch_ascend_engine as launch
import switch_ascend_host as host
import switch_large_dispatch as dispatch
from switch_concurrent_source import checked as checked_frontend
from switch_memory import require_service_data
import switch_rewrite_cost as cost
import switch_rewrite_dataset as dataset
import switch_rewrite_preflight as prep
from switch_screen_budget import terminal_ns
from switch_trial import digest, require
from switch_tuning import bound_sha


def _registered(image):
    """Verify the inventory before it can identify a runtime or a priced profile."""
    registry = json.loads(launch.REGISTRY.read_bytes())
    require(
        type(image) is dict and type(image.get("versions")) is dict,
        "missing Ascend image versions",
    )
    release = image["versions"].get("vllm_ascend")
    require(
        image.keys() == {"schema", "versions", "sources", "worker_pins", "signatures"}
        and image["schema"] == "switch-ascend-image/v1"
        and type(release) is str
        and release in registry
        and all(image[k] == registry[release][k] for k in ("versions", "sources"))
        and image["versions"]["vllm"] == release + "+empty"
        and image["worker_pins"] == {k: image["sources"][k] for k in ("worker", "runner")},
        "need the complete inventory of a registered image",
    )
    launch.inventory.require_signatures(image["signatures"])
    return release


def require_framework(image, *profiles):
    """Match both recorded model stacks to the actual registered build before pricing."""
    release = _registered(image)
    versions = image["versions"]
    allowed = (
        f"vllm={release}|vllm_ascend={release}|cann={versions['cann']}",
        f"vllm={versions['vllm']}|vllm_ascend={release}|cann={versions['cann']}",
    )
    require(
        profiles
        and all(
            type(p) is dict
            and type(p.get("model")) is dict
            and p["model"].get("framework") in allowed
            for p in profiles
        ),
        "model framework and registered Ascend image disagree",
    )


def _image(image, archive_sha256):
    _registered(image)
    delivery.verify(delivery.build(), expected_sha256=archive_sha256)
    return host.identity(image, archive_sha256)


def screen_roles(case, old):
    """Only the new model can have an arrival clock for candidate screening."""
    require(prep.capacity.screen_trace(old) is None, "incumbent requires fixed screening groups")
    trace = prep.capacity.screen_trace(case)
    if trace is not None:
        require(
            all(
                type(profile["baseline"].get("prefix_cache")) is int
                and profile["baseline"]["prefix_cache"] == 0
                for profile in (case, old)
            ),
            "arrival screening requires cold controls",
        )
    return trace


def _bindings(case, catalog, old, hardware, evidence):
    screen_roles(case, old)
    require(
        bound_sha(hardware)
        and bound_sha(evidence)
        and hardware != digest(["unbound", case["hardware"]])
        and hardware != evidence,
        "independent hardware and old-best evidence digests required",
    )
    budget = dispatch.budget
    require(
        not {budget.PIN, budget.funding.PIN, budget.separation.PIN}.intersection(case)
        and digest(case["hardware"]) == digest(old["hardware"])
        and digest(case["checkpoints"]) == catalog["checkpoints_sha256"],
        "need an unpriced case, matching hardware and catalog",
    )
    for profile, side in ((old, "source"), (case, "target")):
        require_service_data(profile["hardware"], profile["model"])
        ref = case["checkpoints"][side]
        model = profile["model"]
        require(
            profile.get("scope") not in ("fixture", "cpu_diagnostic")
            and not any(profile.get(k) for k in ("synthetic", "fixture", "simulated", "demo"))
            and model["name"] == ref["name"]
            and model.get("revision", ref["revision"]) == ref["revision"]
            and all(bound_sha(ref[k]) for k in ("weights_sha256", "tokenizer_bundle_sha256"))
            and "chunked_prefill" not in profile["baseline"],
            "need pinned service profiles with profile-level control chunking",
        )


def coordinated_old(old, image):
    """Only the independently selected 0.30.0 source can carry the external DP flag."""
    require("target_replicas" not in old, "target authorization is not an incumbent")
    marked = "coordinated_dp" in old
    dense = old["model"]["architecture"] == "qwen3_5"
    if marked or dense:
        require(
            "control_study" not in old
            and dense
            and (old["baseline"]["dp"] > 1) is marked
            and (
                not marked
                or old["coordinated_dp"] is True
                and image["versions"]["vllm_ascend"] == "0.30.0"
            ),
            "different old-best replica layout or image",
        )
    return marked


def target_mode(case, image, patch_sha256=None):
    """This approval never applies to the native control or a source study."""
    if "target_replicas" not in case:
        return False
    from switch_ascend_control_pick import check_mode

    require(
        case["target_replicas"] is True
        and not {"control_study", "coordinated_dp"}.intersection(case)
        and image["versions"]["vllm_ascend"] == "0.30.0"
        and patch_sha256 is None,
        "unreviewed target replica mode, patch or image",
    )
    check_mode(case, True)
    cfg = case["baseline"]
    require(
        cfg["pp"] == 1 and cfg["mtp"] == 0 and not cfg["prefix_cache"],
        "target replica profiling needs a cold PP1 native baseline without MTP",
    )
    return True


def target_layout(cfg):
    require(cfg["dp"] > 1, "expected a replica candidate")
    paired_layout(cfg)


def paired_layout(cfg):
    require(
        cfg["pp"] == 1 and cfg["mtp"] == 0 and not cfg["prefix_cache"],
        "target replica profiling requires PP1, no MTP and cold cache",
    )


def _settings(profile, config, batches, devices, label, index=None):
    # Use the same override and fallback as Runtime.bind_plan, including case-level False.
    role = prep.ROLES[label]
    effective, cfg = prep._layout({role: profile, "configs": {label: config}}, label)
    chunk = effective.get("chunked_prefill", True)
    require(cfg["prefix_cache"] == 0, "fixed-batch cache must be disabled")
    options = launch.engine_args(profile["model"]["name"], cfg, chunk, devices)
    if profile["model"]["architecture"] == "qwen3_5":
        if label == "old_best" and profile.get("coordinated_dp") is True:
            options = dict(options, data_parallel_size=1)
        if label == "new_optimized" and profile.get("target_replicas") is True:
            paired_layout(cfg)
            if cfg["dp"] > 1:
                options = dict(options, data_parallel_size=1)
        require(not launch.sync_issues(options), "unsupported synchronous dispatch settings")
    if index is not None:
        label = f"{label}[{index}]"
    require(
        type(batches) is list and len(batches) == len(dataset.WIDTHS),
        f"{label} needs all four batch rates",
    )
    for width, rate in zip(dataset.WIDTHS, batches):
        try:
            cost._rate(rate, width, cfg["mtp"])
        except ValueError as exc:
            raise ValueError(f"{label} batch {width}: {exc}") from exc
    return cfg, chunk


def draft(
    case,
    catalog,
    *,
    old,
    image,
    archive_sha256,
    hardware_sha256,
    old_best_evidence_sha256,
    quotes,
    patch_sha256=None,
    old_original=None,
):
    """Manual DP quotes also need the independently pinned source comparison."""
    if "coordinated_dp" in old or old_original is not None:
        from switch_ascend_incumbent import verify_incumbent

        require(old_original is not None, "missing source comparison original")
        verify_incumbent(
            old_original,
            expected_sha256=old_best_evidence_sha256,
            old=old,
            case=case,
            image=image,
            archive_sha256=archive_sha256,
            hardware_sha256=hardware_sha256,
        )
    return _draft(
        case,
        catalog,
        old=old,
        image=image,
        archive_sha256=archive_sha256,
        hardware_sha256=hardware_sha256,
        old_best_evidence_sha256=old_best_evidence_sha256,
        quotes=quotes,
        patch_sha256=patch_sha256,
    )


def _draft(
    case,
    catalog,
    *,
    old,
    image,
    archive_sha256,
    hardware_sha256,
    old_best_evidence_sha256,
    quotes,
    patch_sha256,
):
    """Assemble an unapproved review after the caller has checked source evidence."""
    try:
        _bindings(case, catalog, old, hardware_sha256, old_best_evidence_sha256)
        require_framework(image, case, old)
        coordinated_old(old, image)
        target_mode(case, image, patch_sha256)
        require(
            not {"control_study", "coordinated_dp"}.intersection(case),
            "source study cannot become a target dispatch",
        )
        native = _image(image, archive_sha256)
        if "concurrent_validation" in case:
            service = case["concurrent_validation"]
            require(
                type(service) is dict
                and checked_frontend(service.get("source"))["version"]
                == image["versions"]["vllm_ascend"]
                and service.get("patch_sha256") == patch_sha256,
                "different concurrent image or treatment",
            )
        require(
            quotes.keys() == {"old_best", "new_native", "candidates"}
            and type(quotes["candidates"]) is list
            and 1 <= len(quotes["candidates"]) <= 129,
            "explicit prices for both controls and one to 129 candidates required",
        )
        cfg = case["baseline"]
        if "concurrent_validation" in case:
            from switch_concurrent_plan import check_supervisor

            check_supervisor(
                service, [old["baseline"], cfg, *(item["config"] for item in quotes["candidates"])]
            )
        devices = cfg["tp"] * cfg["dp"] * cfg["pp"]
        require(devices <= case["hardware"]["devices"], "insufficient devices")
        _settings(old, old["baseline"], quotes["old_best"], devices, "old_best")
        raw, chunk = _settings(case, cfg, quotes["new_native"], devices, "new_native")
        control = prep.settings(raw, chunk)
        seen, candidates = set(), []
        for index, item in enumerate(quotes["candidates"]):
            require(item.keys() == {"config", "batches"}, "unexpected candidate fields")
            cfg, chunk = _settings(
                case, item["config"], item["batches"], devices, "new_optimized", index
            )
            # budget.book indexes stripped configurations, regardless of chunk mode.
            key = digest(cfg)
            require(
                prep.settings(cfg, chunk) != control and key not in seen,
                "unchanged treatment or duplicate quote key",
            )
            seen.add(key)
            pin = host.candidate_identity(image, archive_sha256, cfg, chunk, patch_sha256)
            candidates.append(dict(deepcopy(item), runtime_sha256=pin))
        return dict(
            schema=dispatch.SCHEMA,
            scope="offline_engine",
            case_sha256=digest(case),
            catalog_sha256=digest(catalog),
            workload_sha256=dataset.inspect()["workload_sha256"],
            hardware_sha256=hardware_sha256,
            old=deepcopy(old),
            old_best=dict(
                runtime_sha256=native,
                evidence_sha256=old_best_evidence_sha256,
                batches=deepcopy(quotes["old_best"]),
            ),
            new_native=dict(runtime_sha256=native, batches=deepcopy(quotes["new_native"])),
            candidates=candidates,
        )
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"incomplete review input: {exc}") from exc


def _read(path):
    return json.loads(dispatch.ranking._input(path).read_bytes(), object_pairs_hook=dataset._unique)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for label in ("case", "catalog", "old", "image", "quotes", "out"):
        cli.add_argument("--" + label, type=Path, required=True)
    for label in ("hardware", "old-best-evidence", "archive"):
        cli.add_argument("--" + label + "-sha256", required=True)
    cli.add_argument("--patch-sha256")
    cli.add_argument("--old-original", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--target", type=Path)
    cli.add_argument("--integration", type=Path)
    a = cli.parse_args(argv)
    if bool(a.source) != bool(a.target) or (a.integration and not a.source):
        cli.error("local prepricing needs both --source and --target")
    case, catalog = _read(a.case), _read(a.catalog)
    review = draft(
        case,
        catalog,
        old=_read(a.old),
        image=_read(a.image),
        archive_sha256=a.archive_sha256,
        hardware_sha256=a.hardware_sha256,
        old_best_evidence_sha256=a.old_best_evidence_sha256,
        old_original=a.old_original,
        quotes=_read(a.quotes),
        patch_sha256=a.patch_sha256,
    )
    report = dict(
        status="draft",
        draft_sha256=digest(review),
        workload_sha256=review["workload_sha256"],
        candidate_count=len(review["candidates"]),
        prepriced=False,
        device_requested=False,
        deployment_permitted=False,
    )
    if a.source:
        job = dispatch.prepare(
            a.source,
            a.target,
            case,
            catalog,
            review=review,
            review_sha256=report["draft_sha256"],
            integration=_read(a.integration) if a.integration else None,
        )
        reserves = job["reserves"]
        report.update(
            prepriced=True,
            reserves_sha256=digest(reserves),
            estimated_card_ns={k: terminal_ns(v) for k, v in reserves["quotes"].items()},
        )
        if "concurrent_validation" in case:
            report["concurrent_reserve_ns"] = {
                k: v["concurrent_reserve_ns"] for k, v in reserves["quotes"].items()
            }
    dest = dispatch.ranking._local(a.out)
    for ancestor in reversed(dest.parents):
        require(dispatch.ranking._ordinary(ancestor), "need a plain local output directory")
    data = json.dumps(review, allow_nan=False, sort_keys=True, indent=2).encode()
    with os.fdopen(os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(data)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()

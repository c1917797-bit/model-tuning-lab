"""Stage a private, source-only interface review for the audited Ascend V1 runtime."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import switch_adaptation as adaptation
import switch_arch as arch
import switch_ascend_engine as engine
import switch_ascend_state as state
import switch_large_rank as local
import switch_upstream as upstream
from switch_ascend_lease import _private
from switch_trial import digest, require
from switch_tuning import bound_sha


def _bindings(ticket, pin):
    require(
        bound_sha(pin)
        and digest(ticket) == pin
        and ticket["schema"] == state.SCHEMA
        and ticket["action"] == "review_integration"
        and ticket["phase"] in ("quote", "screen")
        and ticket["required_scope"] == "service"
        and ticket["device_requested"] is False
        and ticket["service_evidence"] is False
        and ticket["deployment_permitted"] is False,
        "need the independently pinned service-state ticket",
    )
    case, catalog, work = (ticket[k] for k in ("case", "catalog", "integration_request"))
    state.require_service_data(case)
    staged = ticket["phase"] == "screen"
    runtime = ticket["expected_runtime_sha256"]
    require(
        state._PINS.intersection(case)
        == ({state.budget.PIN, state.budget.funding.PIN} if staged else set())
        and (bound_sha(runtime) if staged else runtime is None),
        "changed state phase or runtime",
    )
    require(
        catalog["reviewed"] is True
        and catalog["source_sha256"] == work["source_sha256"]
        and catalog["target_sha256"] == work["target_sha256"]
        and catalog["checkpoints_sha256"]
        == work["checkpoints_sha256"]
        == digest(case["checkpoints"])
        and arch._digest(catalog) == work["catalog_sha256"]
        and digest(case) == work["case_sha256"]
        and digest(case["baseline"]) == work["baseline_sha256"]
        and digest(work) == ticket["request_sha256"]
        and work["resumable"] is True
        and not work["removed"]
        and digest(case["state_probe"]) == digest(ticket["state_probe"])
        and digest(ticket["prompt_ids"]) == work["state_probe"]["input_sha256"]
        and case["checkpoints"]["target"]["weights_sha256"]
        == work["state_probe"]["weights_sha256"],
        "changed checkpoints, catalog or state request",
    )
    active, checks = [], {}
    for item in work["selected"]:
        name, covers = item["name"], item["covers"]
        option = catalog["options"][name]
        require(
            name not in active and option["mode"] == item["mode"] and option["covers"] == covers,
            "ambiguous or changed selected cover",
        )
        active.append(name)
        if item["mode"] == item["route"] == "reuse":
            continue
        require(item["mode"] == "adapt", "new implementation needs separate review")
        if option.get("kind") == item["route"] == "configuration":
            checks[name] = dict(delivery="configuration", covers=covers, settings=case["baseline"])
            continue
        specs = upstream.ascend_specs()
        require(
            item["route"] == "interface"
            and option.get("kind") in (None, "interface")
            and name == "verify-runtime"
            and len(covers) == 2
            and set(covers) == specs.keys()
            and digest(option.get("interfaces", specs)) == digest(specs)
            and case["model"]["architecture"] == "qwen3_5",
            "unsupported or conflicting Ascend upstream interfaces",
        )
        checks[name] = dict(delivery="upstream", covers=covers, interfaces=specs)
    return dict(active=sorted(active), checks=checks)


def _paths(rootfs, folder):
    root, dest = local._local(rootfs), local._local(folder)
    for path in (root, dest.parent):
        require(
            path.resolve(strict=True) == path and local._ordinary(path),
            "need unlinked local directories",
        )
    require(
        not dest.exists()
        and not dest.is_symlink()
        and Path(__file__).resolve().parents[1] not in dest.parents
        and (root not in dest.parents or root == root.parent)
        and all(root / tree not in dest.parents for tree in ("vllm-workspace", "usr")),
        "use a fresh private destination outside the repository and image",
    )
    return root, dest


def prepare(rootfs, folder, ticket, *, ticket_sha256, release="0.30.0"):
    """Read an extracted or mounted image, never execute source or grant access to hardware."""
    ticket = deepcopy(ticket)
    bindings = _bindings(ticket, ticket_sha256)
    case, work = ticket["case"], ticket["integration_request"]
    root, dest = _paths(rootfs, folder)
    require(release == "0.30.0", "unsupported Ascend interface release")
    image = engine.audit_image(root, release)
    versions = image["versions"]
    require(
        versions["vllm_ascend"] == release
        and versions["vllm"] == release + "+empty"
        and case["model"]["framework"]
        in (
            f"vllm={release}|vllm_ascend={release}|cann={versions['cann']}",
            f"vllm={release}+empty|vllm_ascend={release}|cann={versions['cann']}",
        ),
        "state ticket and runtime versions disagree",
    )
    models = root / "vllm-workspace/vllm/vllm/model_executor/models"
    sources = {}
    for item in bindings["checks"].values():
        for spec in item.get("interfaces", {}).values():
            name = spec["file"]
            local._input(models / name)
            adaptation._call(models, spec)
            sources[name] = adaptation._read(models, name)
            require(
                sha256(sources[name]).hexdigest() == spec["source_sha256"],
                "changed interface source",
            )
    # Validate the private copies against the original state contract before publishing bindings.
    dest.mkdir(mode=0o700, exist_ok=False)
    _private(dest)
    for name, data in sources.items():
        with (dest / name).open("xb") as file:
            file.write(data)
    adaptation.preflight(dest, work, case, bindings)
    with (dest / "bindings.json").open("x", encoding="utf-8") as file:
        json.dump(bindings, file, allow_nan=False, sort_keys=True, indent=2)
    require(adaptation._load(dest, "bindings.json") == bindings, "binding write failed")
    return dict(
        action="review_bindings",
        ticket_sha256=ticket_sha256,
        image_sha256=digest(image),
        binding_sha256=digest([bindings["active"], bindings["checks"]]),
        files=sorted(sources),
        device_requested=False,
        service_evidence=False,
        deployment_permitted=False,
    )

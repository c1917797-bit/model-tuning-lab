"""Derive local switch jobs from in-process inventories. No serving authority."""

from copy import deepcopy
import json

import switch_checkpoint
from switch_large_search import TEMPLATE
from switch_planner import cover
import switch_rewrite_dataset as dataset
from switch_trial import digest, require

SIDES = {"old": "source", "new": "target"}
ARMS = {"old_native": "old", "new_native": "new", "new_optimized": "new"}
CATALOG = TEMPLATE.with_name("switch_qwen36_qwen38.json")


def _catalog(arch, pair):
    src, dst = arch["source"], arch["target"]
    changed = [n for n in dst["nodes"] if src["signatures"].get(n) != dst["signatures"][n]]
    removed = sorted(set(src["nodes"]) - set(dst["nodes"]))
    require(changed == pair["changed"] and removed == pair["removed"], "component drift")
    provenance = {k + "_sha256": a["sha256"] for k, a in arch.items()}
    prior = json.loads(CATALOG.read_bytes())
    # The tracked hourly estimates refer to exactly one ordered config pair.
    # Recompute the solution even if an earlier transition was supplied.
    if all(prior[k] == v for k, v in provenance.items()):
        require(
            prior["reviewed"] and prior["cost_unit"] == "hours" and prior["interactions"] == [],
            "different historical estimate contract",
        )
        unit = "hours"
        historical = digest(prior)
        options = prior["options"]
    else:
        unit = "interfaces"
        historical = None
        options = {}
        for node in dst["nodes"]:
            options["verify-" + node] = dict(mode="adapt", cost=1, covers=[node])
            options["reuse-" + node] = dict(mode="reuse", cost=0, covers=[node])
    allowed, excluded = {}, {}
    for key, row in sorted(options.items()):
        overlap = sorted(set(row["covers"]) & set(changed))
        if row["mode"] == "reuse" and overlap:
            excluded[key] = overlap
        else:
            allowed[key] = row
    solution = cover(
        dst["nodes"],
        {k: (r["covers"], r["cost"]) for k, r in allowed.items()},
        [],
        intervention={k: {"reuse": 0, "adapt": 2, "new": 3}[r["mode"]] for k, r in allowed.items()},
    )
    catalog = dict(
        **provenance,
        reviewed=False,
        scope="cpu_diagnostic",
        historical_catalog_sha256=historical,
        cost_unit=unit,
        options=allowed,
        interactions=[],
    )
    return catalog, dict(
        **solution,
        unit=unit,
        changed=changed,
        removed=removed,
        excluded=excluded,
        verify=[k for k in solution["selected"] if allowed[k]["mode"] != "reuse"],
        reuse=[k for k in solution["selected"] if allowed[k]["mode"] == "reuse"],
    )


def _case(arch, layout, manifest):
    sha = arch["sha256"]
    require(layout["config_sha256"] == sha, "layout belongs to another config")
    model = dict(
        architecture=arch["model_type"],
        structure=arch["features"],
        config_sha256=sha,
        layer_types=arch["layer_types"],
    )
    pin = None
    if manifest:
        require(
            manifest["schema"] == "switch-checkpoint/v1"
            and manifest["architecture"] == arch["model_type"]
            and manifest["config_sha256"] == sha,
            "inventory belongs to another config",
        )
        if layout["status"] == "index_keys_match":
            require(layout["index"]["sha256"] == manifest["index_sha256"], "different index")
        key = digest(manifest)
        # Bind the whole inventory, including tokenization. A local digest is
        # deliberately independent of a release label or caller-supplied path.
        pin = switch_checkpoint.pin(
            manifest, "local-" + arch["model_type"] + "-" + key[:12], "sha256:" + key
        )
        model.update(
            name=pin["name"],
            revision=pin["revision"],
            **{
                k: manifest[k]
                for k in (
                    "dtype",
                    "weight_index_sha256",
                    "parameter_count",
                    "max_position_embeddings",
                    "vocab_size",
                )
            },
        )
    else:
        model.update(
            name="config-" + sha[:12],
            revision=None,
            estimated_parameters=layout.get("estimated_parameters"),
        )
    return dict(
        schema="switch-auto-case/v1",
        scope="cpu_diagnostic",
        model=model,
        checkpoint=pin,
        layout=layout["status"],
        release_identity_verified=False,
        reviewed=False,
    )


def _arms(cases):
    arms = {}
    for name, role in ARMS.items():
        case = cases[role]
        pin = case["checkpoint"] or {}
        settings = dict(device="cpu", optimized=name == "new_optimized")
        arms[name] = dict(
            side=SIDES[role],
            case_sha256=digest(case),
            model_sha256=pin.get("weights_sha256"),
            tokenizer_sha256=pin.get("tokenizer_bundle_sha256"),
            settings_sha256=digest(settings),
            **settings,
        )
    return arms


def build(pair, layouts, search, transition=None):
    """Prepare both jobs and all three roles without a caller-written case, ID or arm."""
    arch = pair["architectures"]
    manifests = pair.get("manifests", {})
    require(
        pair["schema"] == "switch-pair-intake/v1"
        and set(arch) == set(layouts) == set(SIDES.values())
        and set(manifests) in (set(), set(arch))
        and all(type(m) is dict and m for m in manifests.values()),
        "incomplete pair",
    )
    benchmark = dataset.inspect()
    require(digest(benchmark) == digest(pair["fixed_batch_benchmark"]), "different workload")
    require(
        search["schema"] == "switch-large-search/v1"
        and search.get("config_sha256", arch["target"]["sha256"]) == arch["target"]["sha256"]
        and search["timing_measured"] is False,
        "different capacity screen",
    )
    cases = {
        role: _case(arch[side], layouts[side], manifests.get(side)) for role, side in SIDES.items()
    }
    catalog, plan = _catalog(arch, pair)
    review = ["release_provenance", "engine_runtime", "hardware", "old_best", "quality_references"]
    status = "need_checkpoints"
    if manifests:
        status = "ready_for_local_diagnostic"
        pins = {side: cases[role]["checkpoint"] for role, side in SIDES.items()}
        catalog["checkpoints_sha256"] = digest(pins)
        if pair["tokenizer_changed"]:
            review.append("tokenizer_transfer")
        if pair["layout_gaps"]:
            review.append("auxiliary_layouts")
    else:
        review += ["source_checkpoint", "target_checkpoint"]
    if plan["verify"] or plan["removed"]:
        review.append("integration")
    if transition is not None:
        for side in arch:
            require(
                transition.get(side + "_sha256", arch[side]["sha256"]) == arch[side]["sha256"],
                "different transition pair",
            )
        if transition["action"] == "reject":
            status = "review_transition"
    if any(v["status"] == "index_mismatch" for v in layouts.values()):
        status = "review_index"
    template = json.loads(TEMPLATE.read_bytes())
    return deepcopy(
        dict(
            schema="switch-auto-onboard/v1",
            scope="cpu_diagnostic",
            status=status,
            cases=cases,
            arms=_arms(cases),
            catalog=catalog,
            cover=plan,
            fixed_batch_benchmark=benchmark,
            capacity=dict(
                status=search["status"],
                screen_sha256=digest(search),
                candidate_count=len(search["candidates"]),
                template_sha256=digest(template),
                hardware_assumption=template["hardware"],
                selected=None,
            ),
            review_required=review,
            reviewed=False,
            release_identity_verified=False,
            operator_change_authorized=False,
            device_requested=False,
            deployment_permitted=False,
        )
    )

"""Prepare and bind independent auxiliary reviews without granting a service run."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import switch_ascend_aux_source as source
import switch_auxiliary as auxiliary
import switch_checkpoint as checkpoint
import switch_large_layout as layout
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

SIDES = ("source", "target")
ROLES = {"mtp": "qwen3_5_mtp.py", "vision": "modeling_qwen3_5.py"}
SCHEMA = "switch-ascend-aux-review/v1"
DECISION = "switch-ascend-aux-decision/v1"


def _inputs(roots, draft, manifests):
    case = draft["case"]
    catalog = draft["catalog"]
    require(
        draft["schema"] == "switch-ascend-onboard/v1"
        and draft["action"] == "review_inputs"
        and draft["case_sha256"] == digest(case)
        and draft["reviewed"] is False
        and catalog["reviewed"] is False
        and not {"auxiliary_layouts", "target_references"}.intersection(catalog)
        and case["checkpoints"].keys() == manifests.keys() == roots.keys() == set(SIDES)
        and catalog["checkpoints_sha256"] == digest(case["checkpoints"])
        and draft["layout_gaps"] == auxiliary.gaps(manifests, {}),
        "need the original unapproved pair and both inventories",
    )
    configs = {}
    for side in SIDES:
        info = manifests[side]
        pin = case["checkpoints"][side]
        profile = (case if side == "target" else draft["old"])["model"]
        origin = draft["origins"][side]
        path = Path(roots[side]).absolute()
        require(path.resolve(strict=True) == path, "expected unlinked model root")
        cfg, sha = layout._read(path / "config.json", 4 << 20)
        require(
            info["schema"] == "switch-checkpoint/v1"
            and pin == checkpoint.pin(info, profile["name"], profile["revision"])
            and origin["status"] == "match"
            and origin["shards_match"] is True
            and origin["manifest_sha256"] == pin["manifest_sha256"]
            and sha
            == profile["config_sha256"]
            == info["config_sha256"]
            == catalog[side + "_sha256"]
            and info["architecture"] == profile["architecture"] == "qwen3_5"
            and info["dtype"] == profile["dtype"] == "BF16"
            and info["unverified_layout_tensors"] == 0
            and info["auxiliary"].keys() == ROLES.keys(),
            "different checkpoint, origin or incomplete auxiliary layout",
        )
        configs[side] = cfg
    return configs


def _records(manifests, export):
    require(
        export["schema"] == "switch-ascend-aux-source/v1"
        and export["method"] == "transformers_meta_and_vllm_declarations"
        and export["sources"] == source.PINS
        and export["script_sha256"] == script_id("switch_ascend_aux_source.py")
        and export["layouts"].keys() == set(SIDES)
        and all(
            export[k] is False
            for k in ("weights_read", "device_requested", "service_evidence", "reviewed")
        ),
        "unverified implementation export",
    )
    records = {}
    for side in SIDES:
        info = manifests[side]
        tables = export["layouts"][side]
        require(tables.keys() == ROLES.keys(), "missing independent auxiliary branch")
        records[side] = {}
        for role, filename in ROLES.items():
            row = info["auxiliary"][role]
            table = tables[role]
            require(
                row["declared"] is True
                and row["status"] == "shape_match"
                and row["profile"] == auxiliary.PROFILES[role]
                and row["prefix"] == auxiliary.PREFIXES[role][0]
                and type(table) is dict
                and len(table) == row["tensors"] == row["expected_tensors"] > 0
                and digest(table) == row["layout_sha256"],
                "independent reference mismatch for " + side + " " + role,
            )
            records[side][role] = dict(
                profile=row["profile"],
                manifest_sha256=digest(info),
                layout_sha256=digest(table),
                model_source_sha256=source.PINS[filename],
            )
    return records


def _report(draft, manifests, export):
    return dict(
        schema=SCHEMA,
        case_sha256=draft["case_sha256"],
        catalog_sha256=digest(draft["catalog"]),
        checkpoints_sha256=digest(draft["case"]["checkpoints"]),
        records=_records(manifests, export),
        export=export,
        export_sha256=digest(export),
        review_script_sha256=script_id("switch_ascend_aux_review.py"),
        action="need_independent_review",
        reviewed=False,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )


def prepare(source_dir, target_dir, *, rootfs, draft, manifests):
    """Reuse the pinned scan to propose a review, never as a replacement for admission."""
    roots = dict(source=source_dir, target=target_dir)
    configs = _inputs(roots, draft, manifests)
    export = source.collect(rootfs, configs)
    require(_inputs(roots, draft, manifests) == configs, "config changed during export")
    return _report(draft, manifests, export)


def attach(source_dir, target_dir, *, rootfs, draft, manifests):
    """Preserve the approvals pending on the input. The output must remain private."""
    require("auxiliary_reference" not in draft, "reference already attached")
    packet = prepare(source_dir, target_dir, rootfs=rootfs, draft=draft, manifests=manifests)
    return dict(
        draft,
        auxiliary_reference=dict(
            packet=packet, packet_sha256=digest(packet), manifests=deepcopy(manifests)
        ),
    )


def bind(
    source_dir, target_dir, *, rootfs, draft, manifests, packet, review, expected_review_sha256
):
    """Read an independently pinned approval. Keep the broader catalog unapproved."""
    require(
        type(review) is bytes
        and 0 < len(review) <= 1 << 20
        and bound_sha(expected_review_sha256)
        and sha256(review).hexdigest() == expected_review_sha256,
        "need original independently approved review bytes",
    )
    decision = json.loads(review.decode("utf-8-sig"), object_pairs_hook=checkpoint._unique)
    require(
        type(decision) is dict
        and decision.keys() == {"schema", "reviewer_sha256", "packet_sha256", "decisions"}
        and decision["schema"] == DECISION
        and bound_sha(decision["reviewer_sha256"])
        and decision["reviewer_sha256"] not in (digest(packet), expected_review_sha256)
        and decision["packet_sha256"] == digest(packet)
        and decision["decisions"] == {s: {k: "approve" for k in ROLES} for s in SIDES},
        "need independent approval of all four references for this packet",
    )
    _inputs(dict(source=source_dir, target=target_dir), draft, manifests)
    _, image, files = source._source(rootfs)
    export = packet["export"]
    require(
        digest(_report(draft, manifests, export)) == digest(packet)
        and export["image_sha256"] == digest(image)
        and export["contract"] == source._mtp_contract(files["qwen3_5_mtp.py"]),
        "stale or different auxiliary packet",
    )
    proofs = {
        s: {
            k: dict(r, reviewed=True, review_sha256=expected_review_sha256) for k, r in rows.items()
        }
        for s, rows in packet["records"].items()
    }
    require(not auxiliary.gaps(manifests, proofs), "unresolved auxiliary layouts")
    return dict(deepcopy(draft["catalog"]), auxiliary_layouts=proofs)

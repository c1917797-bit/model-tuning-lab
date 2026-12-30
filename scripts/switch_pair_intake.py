"""Prepare both local model inputs for independent review. Never authorize a switch."""

import argparse
import hashlib
import json
from pathlib import Path

import switch_arch
import switch_auxiliary
import switch_checkpoint
import switch_rewrite_dataset
from switch_trial import digest, require

SIDES = ("source", "target")


def _local(path):
    path = Path(path)
    require(not str(path).startswith(("//", "\\\\")), "local input required")
    return path


def _metadata(path, arch):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == arch["sha256"], "config changed during intake")
    cfg = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=switch_checkpoint._unique)
    digest(cfg)
    return cfg


def _model(target, manifest, ref, target_config):
    model = dict(
        name=ref["name"],
        revision=ref["revision"],
        architecture=target["model_type"],
        structure=target["features"],
        layer_types=target["layer_types"],
        **{
            k: manifest[k]
            for k in (
                "config_sha256",
                "weight_index_sha256",
                "parameter_count",
                "max_position_embeddings",
                "dtype",
            )
        },
    )
    if "vision" in target["nodes"]:
        model["vision_config"] = target_config.get("vision_config") or target_config.get(
            "text_config", {}
        ).get("vision_config")
        require(isinstance(model["vision_config"], dict), "missing vision config")
    return model


def _draft(arch, manifests, identities, target_config):
    pair = {k: switch_checkpoint.pin(manifests[k], *identities[k]) for k in SIDES}
    model = _model(arch["target"], manifests["target"], pair["target"], target_config)
    return dict(
        case=dict(checkpoints=pair, model=model),
        catalog=dict(
            source_sha256=arch["source"]["sha256"],
            target_sha256=arch["target"]["sha256"],
            checkpoints_sha256=digest(pair),
        ),
    )


def intake(source, target, *, source_id=None, target_id=None):
    """One pass over each checkpoint. All pins are proposals, never attestations."""
    paths = dict(source=_local(source), target=_local(target))
    folders = all(p.is_dir() for p in paths.values())
    manifests = {k: switch_checkpoint.inventory(p) for k, p in paths.items()} if folders else {}
    return _describe(paths, manifests, source_id=source_id, target_id=target_id)


def _describe(paths, manifests, *, source_id=None, target_id=None):
    """Share in-process inventories with transition.assess, never load a submitted manifest."""
    ids = dict(source=source_id, target=target_id)
    folders = all(p.is_dir() for p in paths.values())
    require(set(manifests) == (set(SIDES) if folders else set()), "missing inventory")
    require(
        folders or all(p.is_file() for p in paths.values()),
        "need two directories or two config files",
    )
    named = source_id is not None or target_id is not None
    if named:
        require(
            folders
            and all(
                type(label) in (tuple, list)
                and len(label) == 2
                and all(type(v) is str and v.strip() == v and 0 < len(v) <= 200 for v in label)
                for label in ids.values()
            ),
            "provide both names and revisions with two model directories",
        )
    benchmark = switch_rewrite_dataset.inspect()
    configs = {k: p / "config.json" if folders else p for k, p in paths.items()}
    architectures = {k: switch_arch.inspect_config(p) for k, p in configs.items()}
    metadata = {k: _metadata(p, architectures[k]) for k, p in configs.items()}
    src, dst = (architectures[k] for k in SIDES)
    changed = [n for n in dst["nodes"] if src["signatures"].get(n) != dst["signatures"][n]]
    report = dict(
        schema="switch-pair-intake/v1",
        identity_scope="local_inventory" if folders else "config_only",
        architectures=architectures,
        changed=changed,
        removed=sorted(set(src["nodes"]) - set(dst["nodes"])),
        unchanged_signatures=[n for n in dst["nodes"] if n not in changed],
        reviewed=False,
        release_identity_verified=False,
        operator_change_authorized=False,
        device_requested=False,
        deployment_permitted=False,
        fixed_batch_benchmark=benchmark,
    )
    if not folders:
        return dict(
            report,
            action="need_checkpoints",
            missing=["source_checkpoint", "target_checkpoint", "release_provenance"],
            auxiliary_requirements={
                k: switch_auxiliary.requirements(metadata[k], architectures[k]) for k in SIDES
            },
        )
    require(
        all(architectures[k]["sha256"] == manifests[k]["config_sha256"] for k in SIDES),
        "model configuration changed after inventory",
    )
    a, b = (manifests[k] for k in SIDES)
    different_tokens = a["tokenizer_bundle_sha256"] != b["tokenizer_bundle_sha256"]
    gaps = switch_auxiliary.gaps(manifests, {})
    report.update(
        manifests=manifests,
        layout_gaps=gaps,
        tokenizer_changed=different_tokens,
        same_weight_content=a["weights_sha256"] == b["weights_sha256"],
        needs_new_target_references=different_tokens,
    )
    if not named:
        return dict(report, action="need_identities")
    report.update(draft=_draft(architectures, manifests, ids, metadata["target"]))
    return dict(
        report,
        action="review_checkpoint"
        if gaps
        else "review_tokenizer"
        if different_tokens
        else "review_provenance",
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("--source-id", nargs=2, metavar=("NAME", "REVISION"))
    cli.add_argument("--target-id", nargs=2, metavar=("NAME", "REVISION"))
    cli.add_argument("--out", type=Path, help="new private JSON file outside model directories")
    args = cli.parse_args(argv)
    try:
        if args.out:
            out = _local(args.out).resolve()
            require(
                all(
                    p.resolve() not in out.parents
                    for p in (args.source, args.target)
                    if _local(p).is_dir()
                ),
                "keep intake outside checkpoints",
            )
        result = intake(
            args.source, args.target, source_id=args.source_id, target_id=args.target_id
        )
        payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
        if args.out:
            with out.open("x", encoding="utf-8") as f:
                f.write(payload + "\n")
            print(
                json.dumps(
                    {
                        k: result[k]
                        for k in (
                            "action",
                            "identity_scope",
                            "changed",
                            "reviewed",
                            "device_requested",
                        )
                    }
                )
            )
        else:
            print(payload)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        ArithmeticError,
        RecursionError,
    ) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()

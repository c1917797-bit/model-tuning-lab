"""Derive a reviewable upstream interface catalog from a known local decoder.

No model code is imported. A draft can never self-approve a new service.
"""

import argparse
import hashlib
import json
from pathlib import Path

from switch_arch import _cost, inspect_config
from switch_gated_norm import SOURCE
from switch_trial import digest, require

FILENAME = "modeling_qwen3_next.py"
# Unbound signatures for the audited Transformers implementation only.
# Re-verify the complete file before accepting its decorated entry points.
ROLES = {
    "model": ("Qwen3NextForCausalLM.forward", 1, ["inputs_embeds", "past_key_values", "use_cache"]),
    "graph": (
        "Qwen3NextDecoderLayer.forward",
        2,
        ["position_embeddings", "past_key_values", "cache_position"],
    ),
    "cache": ("Qwen3NextDynamicCache.update", 5, []),
    "attention": (
        "Qwen3NextAttention.forward",
        1,
        [
            "hidden_states",
            "position_embeddings",
            "attention_mask",
            "past_key_values",
            "cache_position",
        ],
    ),
    "linear_attention": (
        "Qwen3NextGatedDeltaNet.forward",
        1,
        ["hidden_states", "cache_params", "cache_position", "attention_mask"],
    ),
    "ffn": ("Qwen3NextSparseMoeBlock.forward", 2, []),
}


def spec(role):
    symbol, n, keys = ROLES[role]
    return dict(
        file=FILENAME, source_sha256=SOURCE, symbol=symbol, positional=n, keywords=list(keys)
    )


# Exact V1 source bytes and unbound call forms for the reviewed 0.30.0 image.
# Never whitelist a decorator, package path, class or method name on its own.
_ASCEND_FORWARDS = {
    "model": (
        "qwen3_5.py",
        "3abeac36180df7bd1bd96b1a7c698a8f212d92c063026420cbdd16d1980e90e6",
        "Qwen3_5ForConditionalGeneration.forward",
        ("input_ids", "positions"),
    ),
    "graph": (
        "qwen3_next.py",
        "4fa5112ac2bf7886d41d9e1f6c3da8793620d1ec49c961b31e9609459a6a7f7a",
        "Qwen3NextDecoderLayer.forward",
        ("hidden_states", "residual", "positions"),
    ),
}


def ascend_specs():
    return {
        role: dict(file=file, source_sha256=pin, symbol=symbol, positional=1, keywords=list(keys))
        for role, (file, pin, symbol, keys) in _ASCEND_FORWARDS.items()
    }


def recognized(record):
    pin = digest(record)
    return any(pin == digest(slot) for slot in (*map(spec, ROLES), *ascend_specs().values()))


def draft(source, target, model_path, costs, *, pins=None):
    """Offer reuse and upstream adaptation to the existing exact-cover solver."""
    from switch_adaptation import _call

    src, dst = inspect_config(source), inspect_config(target)
    path = Path(model_path)
    require(
        path.name == FILENAME
        and not path.is_symlink()
        and path.is_file()
        and path.stat().st_size <= 4 * 1024**2
        and hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE,
        "unsupported or changed upstream source",
    )
    require(
        dst["model_type"] == "qwen3_next"
        and set(dst["nodes"]) == set(ROLES)
        and dst["features"]["full_layers"]
        and dst["features"]["linear_layers"],
        "need the supported hybrid decoder with full and recurrent layers",
    )
    require(
        isinstance(costs, dict) and set(costs) == set(ROLES), "need estimated hours per component"
    )
    raw = Path(target)
    cfg = json.loads((raw / "config.json" if raw.is_dir() else raw).read_text(encoding="utf-8-sig"))
    text = cfg.get("text_config", cfg)
    step = text.get("decoder_sparse_step", 1)
    dense = text.get("mlp_only_layers", [])
    require(
        type(step) is int
        and step > 0
        and isinstance(dense, list)
        and any((i + 1) % step == 0 and i not in dense for i in range(len(dst["layer_types"]))),
        "no sparse expert interface in selected decoder",
    )
    options = {}
    dense_ffn = dict(
        file=FILENAME,
        source_sha256=SOURCE,
        symbol="Qwen3NextMLP.forward",
        positional=2,
        keywords=[],
    )
    _call(path.resolve().parent, dense_ffn)
    for role in dst["nodes"]:
        item = spec(role)
        _call(path.resolve().parent, item)
        if src["signatures"].get(role) == dst["signatures"][role]:
            options["keep-" + role] = dict(mode="reuse", covers=[role], cost=0)
        options["upstream-" + role] = dict(
            mode="adapt",
            kind="interface",
            covers=[role],
            cost=_cost(costs[role]),
            interfaces={role: item},
        )
    catalog = dict(
        cost_unit="hours",
        options=options,
        interactions=[],
        reviewed=False,
        source_sha256=src["sha256"],
        target_sha256=dst["sha256"],
        evidence="Unreviewed source inventory. Check the estimated hours, bindings and checkpoints.",
        upstream_source_sha256=SOURCE,
        dense_and_shared_ffn=dense_ffn,
    )
    if pins is not None:
        require(set(pins) == {"source", "target"}, "incomplete model pair")
        catalog["checkpoints_sha256"] = digest(pins)
    return catalog


def freeze(selected, catalog):
    if "upstream_source_sha256" not in catalog:
        return {}
    require(catalog["upstream_source_sha256"] == SOURCE, "unknown upstream map")
    interfaces = {}
    for item in selected:
        if item["route"] != "interface":
            continue
        row = catalog["options"][item["name"]]
        expected = {role: spec(role) for role in item["covers"]}
        require(digest(row.get("interfaces")) == digest(expected), "unbound upstream role")
        interfaces[item["name"]] = expected
    return {"upstream_interfaces": interfaces} if interfaces else {}


def bindings(work):
    """Populate only upstream work for the selected cover. Never infer local changes."""
    require(work["resumable"] and work.get("upstream_interfaces"), "need bound upstream work")
    checks = {}
    for item in work["selected"]:
        if item["route"] == "reuse":
            continue
        name = item["name"]
        expected = {role: spec(role) for role in item["covers"]}
        require(
            item["route"] == "interface"
            and digest(expected) == digest(work["upstream_interfaces"].get(name)),
            "changed upstream binding",
        )
        checks[name] = dict(delivery="upstream", covers=item["covers"], interfaces=expected)
    require(set(checks) == set(work["upstream_interfaces"]), "unexpected upstream roles")
    return dict(active=sorted(x["name"] for x in work["selected"]), checks=checks)


def main(argv=None):
    from switch_loop import load

    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "model", "costs", "case", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args(argv)
    catalog = draft(
        args.source,
        args.target,
        args.model,
        load(args.costs),
        pins=load(args.case).get("checkpoints"),
    )
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, sort_keys=True, allow_nan=False)
    print(
        json.dumps(
            dict(
                action="review_catalog",
                options=sorted(catalog["options"]),
                device_requested=False,
                deployment_permitted=False,
            )
        )
    )


if __name__ == "__main__":
    main()

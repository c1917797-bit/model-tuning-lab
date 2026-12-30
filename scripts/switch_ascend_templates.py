"""Read the actual template and stop metadata for two local text checkpoints.

Standard library only. Never render untrusted templates, load a model, or use devices.
"""

import argparse
import hashlib
import json
from pathlib import Path


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _unique(items):
    _check(len(items) == len(dict(items)), "duplicate metadata key")
    return dict(items)


def _raw(root, name, optional=False):
    path = root / name
    _check(not path.is_symlink(), "linked metadata")
    if optional and not path.exists():
        return None
    size = path.stat().st_size
    _check(path.is_file() and 0 < size <= (8 << 20), "invalid metadata")
    blob = path.read_bytes()
    _check(len(blob) == size, "changed metadata size")
    return blob.decode("utf-8-sig")


def inspect_model(root):
    root = Path(root)
    _check(root.is_dir() and not root.is_symlink(), "expected local model directory")
    _check(
        all(p.name == "chat_template.jinja" for p in root.glob("chat_template*")),
        "multiple templates need explicit review",
    )
    config = json.loads(_raw(root, "tokenizer_config.json"), object_pairs_hook=_unique)
    generation = json.loads(_raw(root, "generation_config.json"), object_pairs_hook=_unique)
    _check(
        type(config) is dict and type(generation) is dict and not config.get("auto_map"),
        "unsupported tokenizer metadata",
    )
    inline = config.get("chat_template")
    separate = _raw(root, "chat_template.jinja", optional=True)
    _check(
        inline is None or separate is None or inline == separate,
        "conflicting inline and standalone templates",
    )
    text = separate if separate is not None else inline
    _check(text is None or (type(text) is str and text.strip()), "ambiguous template selection")
    stops = generation.get("eos_token_id")
    stops = stops if type(stops) is list else [stops]
    _check(
        stops and all(type(i) is int and i >= 0 for i in stops) and len(set(stops)) == len(stops),
        "invalid generation stops",
    )
    return dict(template_sha256=_digest(text), template_available=text is not None, stop_ids=stops)


def inspect_pair(source, target):
    old, new = inspect_model(source), inspect_model(target)
    arms = dict(
        old_best=old["template_sha256"],
        new_native=new["template_sha256"],
        new_optimized=new["template_sha256"],
    )
    return dict(
        schema="switch-ascend-templates/v1",
        source=old,
        target=new,
        arm_templates=arms,
        template_sha256=_digest(arms),
        shared_template=old["template_sha256"] == new["template_sha256"],
        same_stop_ids=old["stop_ids"] == new["stop_ids"],
        device_requested=False,
        quality_measured=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path)
    args = cli.parse_args()
    print(json.dumps(inspect_pair(args.source, args.target), sort_keys=True))

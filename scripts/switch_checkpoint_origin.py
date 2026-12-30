"""Compare one fresh local inventory with a separately pinned ModelScope listing."""

import hashlib
import json
from pathlib import PureWindowsPath
import re

import switch_checkpoint as checkpoint
from switch_trial import digest, require
from switch_weight_files import INDEX

_METADATA = {"config.json", *checkpoint.TOKEN_FILES, *checkpoint.auxiliary.PROCESSORS}
_WEIGHT = ".safetensors"
# Mirror the sidecar families that checkpoint._read rejects when unrecognized.
_SIDECARS = (
    "tokenizer",
    "chat_template",
    "vocab.",
    "spiece",
    "sentencepiece",
    "added_tokens",
    "merges.",
    "processor",
    "preprocessor",
    "image_processor",
    "image_preprocessor",
    "video_processor",
    "video_preprocessor",
)


def _sha(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{64}", value) and value != "0" * 64


def _listing(raw, expected_sha256):
    require(
        type(raw) is bytes
        and 0 < len(raw) <= 16 << 20
        and hashlib.sha256(raw).hexdigest() == expected_sha256,
        "different or invalid ModelScope listing bytes",
    )
    try:
        body = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=checkpoint._unique)
        digest(body)  # Reject non-finite numbers, including outside the selected fields.
    except RecursionError as exc:
        raise ValueError("invalid ModelScope listing") from exc
    require(
        type(body) is dict
        and type(body.get("Code")) is int
        and body["Code"] == 200
        and body.get("Success") is True
        and type(body.get("Data")) is dict
        and type(body["Data"].get("Files")) is list
        and body["Data"]["Files"],
        "need the full successful ModelScope file listing",
    )
    seen, meta, shards = set(), {}, {}
    for row in body["Data"]["Files"]:
        require(type(row) is dict, "malformed ModelScope file entry")
        name = row.get("Path")
        require(
            type(name) is str
            and name == row.get("Name")
            and re.fullmatch(r"[a-zA-Z0-9._-]{1,255}", name)
            and not name.endswith(".")
            and not PureWindowsPath(name).is_reserved()
            and name.lower() not in seen,
            "ambiguous or unsafe ModelScope filename",
        )
        seen.add(name.lower())
        revision = row.get("Revision")
        require(
            row.get("Type") == "blob"
            and type(row.get("Size")) is int
            and row["Size"] >= 0
            and _sha(row.get("Sha256"))
            and type(revision) is str
            and re.fullmatch("[a-f0-9]{40}", revision)
            and revision != "0" * 40,
            "invalid ModelScope file metadata",
        )
        if name.lower().endswith(_WEIGHT):
            shards[name] = row["Sha256"]
        elif (
            name.lower() in _METADATA
            or name.lower().endswith(".safetensors.index.json")
            or name.lower().startswith(_SIDECARS)
        ):
            meta[name] = row["Sha256"]
    return meta, shards


def compare(info, raw, *, expected_sha256):
    """Compare bytes by name and hash. Neither a release attestation nor an approval."""
    expected, shards = _listing(raw, expected_sha256)
    require(
        type(info) is dict
        and info.get("schema") == "switch-checkpoint/v1"
        and type(info.get("shards")) is int
        and info["shards"] > 0
        and _sha(info.get("shards_sha256"))
        and _sha(info.get("config_sha256"))
        and "index_sha256" in info
        and (info["index_sha256"] is None or _sha(info["index_sha256"]))
        and type(info.get("tokenizer_files")) is dict
        and {"tokenizer.json", "tokenizer_config.json"}
        <= info["tokenizer_files"].keys()
        <= _METADATA - {"config.json"}
        and all(_sha(value) for value in info["tokenizer_files"].values()),
        "need a complete switch-checkpoint inventory",
    )
    local = {"config.json": info["config_sha256"], **info["tokenizer_files"]}
    if info["index_sha256"] is not None:
        local[INDEX] = info["index_sha256"]
    missing = sorted(expected.keys() - local.keys())
    extra = sorted(local.keys() - expected.keys())
    changed = sorted(k for k in local.keys() & expected.keys() if local[k] != expected[k])
    # The existing inventory commits to the complete sorted list of (filename, SHA).
    # A failed group cannot identify any single damaged shard.
    shard_group = digest(sorted(shards.items()))
    shards_match = len(shards) == info["shards"] and shard_group == info["shards_sha256"]
    matched = len(local) - len(extra) - len(changed)
    return dict(
        schema="switch-checkpoint-origin/v1",
        status="match" if shards_match and not (missing or extra or changed) else "mismatch",
        listing_sha256=expected_sha256,
        manifest_sha256=digest(info),
        missing_local=missing,
        extra_local=extra,
        changed=changed,
        shards_match=shards_match,
        listed_shards=len(shards),
        local_shards=info["shards"],
        listed_shards_sha256=shard_group,
        local_shards_sha256=info["shards_sha256"],
        matched_files=matched + (len(shards) if shards_match else 0),
        checked_files=len(expected.keys() | local.keys()) + max(len(shards), info["shards"]),
        release_identity_verified=False,
        device_requested=False,
        deployment_permitted=False,
    )

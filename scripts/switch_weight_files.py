"""Verify local safetensors storage without instantiating a model or decoding tensor data."""

from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import sys

INDEX = "model.safetensors.index.json"
CHUNK = 1 << 20
MAX_JSON = 64 << 20
# Byte width and exact str(tensor.dtype) used by switch_state_capture.weights.
FORMATS = {
    "BOOL": (1, "bool"),
    "U8": (1, "uint8"),
    "I8": (1, "int8"),
    "U16": (2, "uint16"),
    "I16": (2, "int16"),
    "U32": (4, "uint32"),
    "I32": (4, "int32"),
    "U64": (8, "uint64"),
    "I64": (8, "int64"),
    "F16": (2, "float16"),
    "BF16": (2, "bfloat16"),
    "F32": (4, "float32"),
    "F64": (8, "float64"),
    "F8_E4M3": (1, "float8_e4m3fn"),
    "F8_E5M2": (1, "float8_e5m2"),
    "C64": (8, "complex64"),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _digest(obj):
    # Match switch_trial.digest without importing the planner or its numeric dependencies in MAIN.
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _unique(items):
    require(len(items) == len(dict(items)), "duplicate safetensors JSON key")
    return dict(items)


def _invalid(_):
    raise ValueError("nonfinite metadata")


def _object(raw):
    obj = json.loads(raw.decode("utf8"), object_pairs_hook=_unique, parse_constant=_invalid)
    require(isinstance(obj, dict), "expected safetensors JSON object")
    return obj


def _index_object(raw):
    """Keep the original numeric lexeme exact, including decimal and exponent forms."""
    try:
        obj = json.loads(
            raw.decode("utf8"),
            object_pairs_hook=_unique,
            parse_constant=_invalid,
            parse_float=Decimal,
            parse_int=Decimal,
        )
    except InvalidOperation as exc:
        raise ValueError("invalid index number") from exc
    require(type(obj) is dict, "expected safetensors JSON object")
    meta = obj.get("metadata", {})
    if type(meta) is dict and "total_size" in meta:
        value = meta["total_size"]
        # Bound before int() so a huge exponent cannot expand into a huge integer.
        require(
            type(value) is Decimal
            and value.is_finite()
            and 0 <= value <= sys.maxsize
            and value == value.to_integral_value(),
            "invalid declared tensor bytes",
        )
        meta["total_size"] = int(value)
    return obj


def _plain(info):
    return not (
        getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _identity(info):
    require(
        stat.S_ISREG(info.st_mode) and _plain(info) and info.st_nlink == 1,
        "expected a regular checkpoint file without links",
    )
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _reader(path, identity):
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    with os.fdopen(os.open(path, flags), "rb") as stream:
        require(
            _identity(os.fstat(stream.fileno())) == identity, "checkpoint changed before reading"
        )
        yield stream
        require(
            _identity(os.fstat(stream.fileno())) == identity, "checkpoint changed while reading"
        )


def _inventory(root):
    # Never open a path taken from JSON. Discover flat file names first.
    for folder in (*reversed(root.parents), root):
        info = folder.lstat()
        require(stat.S_ISDIR(info.st_mode) and _plain(info), "expected local checkpoint directory")
    entries = {}
    for path in root.iterdir():
        name = path.name
        if not name.lower().endswith((".safetensors", ".safetensors.index.json")):
            continue
        require(
            name == INDEX
            or (
                re.fullmatch(r"[a-zA-Z0-9._-]+\.safetensors", name)
                and not PureWindowsPath(name).is_reserved()
            ),
            "invalid local shard or index name",
        )
        entries[name] = _identity(path.lstat())
    require(len(entries) == len({name.lower() for name in entries}), "ambiguous shard names")
    return entries


def _numbered(names):
    # An index can be truncated together with its shards. Check the declared part counts too.
    groups = {}
    for name in names:
        match = re.fullmatch(r"(.+)-(\d+)-of-(\d+)\.safetensors", name)
        if match:
            family = match.group(1)
            part, total = map(int, match.groups()[1:])
            n, seen = groups.setdefault(family, (total, set()))
            require(
                n == total and 1 <= part <= n and part not in seen, "inconsistent numbered shards"
            )
            seen.add(part)
    require(all(len(seen) == total for total, seen in groups.values()), "missing numbered shards")


def _layout(header, size):
    metadata = header.pop("__metadata__", {})
    require(
        isinstance(metadata, dict)
        and all(isinstance(v, str) for v in metadata.values())
        and header,
        "invalid or empty safetensors header",
    )
    rows = []
    for name, item in header.items():
        require(
            name
            and name.strip() == name
            and name.isprintable()
            and isinstance(item, dict)
            and set(item) == {"dtype", "shape", "data_offsets"},
            "invalid tensor declaration",
        )
        dtype, shape, offsets = item["dtype"], item["shape"], item["data_offsets"]
        require(isinstance(dtype, str) and dtype in FORMATS, "unsupported safetensors dtype")
        require(
            isinstance(shape, list)
            and isinstance(offsets, list)
            and len(offsets) == 2
            and all(type(v) is int for v in offsets),
            "invalid tensor dimensions or offsets",
        )
        count = 1
        for dim in shape:
            require(type(dim) is int and 0 <= dim <= sys.maxsize, "invalid tensor dimension")
            count *= dim
            require(count <= sys.maxsize, "tensor size overflow")
        a, b = offsets
        require(
            0 <= a <= b <= size and b - a == count * FORMATS[dtype][0],
            "tensor offsets or byte size mismatch",
        )
        rows.append((a, b, name, count))
    rows.sort()
    cursor = 0
    for a, b, _, _ in rows:
        require(a == cursor, "overlap or gap in safetensors offsets")
        cursor = b
    require(cursor == size, "safetensors offsets leave unclaimed bytes")
    return rows


def _read_shard(root, file, identity, expected, tensors, unmatched):
    with _reader(root / file, identity) as stream:
        prefix = stream.read(8)
        length = int.from_bytes(prefix, "little")
        require(0 < length <= min(MAX_JSON, identity[2] - 8), "invalid safetensors header offsets")
        raw = stream.read(length)
        require(raw.startswith(b"{") and len(raw) == length, "invalid safetensors header")
        header = _object(raw)
        size = identity[2] - 8 - length
        rows = _layout(header, size)
        require(expected is None or set(header) == expected, "tensor index and shard disagree")
        shard = hashlib.sha256(prefix)
        shard.update(raw)
        elements = 0
        for a, b, name, count in rows:
            require(name not in tensors, "duplicate checkpoint tensor")
            elements += count
            if count == 0:
                unmatched.add("empty_tensor")
            tensor = hashlib.sha256()
            remaining = b - a
            while remaining:
                chunk = stream.read(min(CHUNK, remaining))
                require(chunk, "safetensors offsets exceed truncated payload")
                shard.update(chunk)
                tensor.update(chunk)
                remaining -= len(chunk)
            tensors[name] = dict(
                shape=header[name]["shape"],
                dtype=header[name]["dtype"],
                shard=file,
                sha256=tensor.hexdigest(),
            )
        require(not stream.read(1), "trailing bytes beyond safetensors offsets")
    return size, elements, shard.hexdigest()


def _inspect(root):
    entries = _inventory(root)
    names = sorted(set(entries) - {INDEX})
    _numbered(names)
    expected = {}
    index_sha = declared = None
    if INDEX in entries:
        with _reader(root / INDEX, entries[INDEX]) as stream:
            require(0 < entries[INDEX][2] <= MAX_JSON, "invalid weight index length")
            raw = stream.read(entries[INDEX][2])
            index_sha = hashlib.sha256(raw).hexdigest()
            index = _index_object(raw)
        metadata = index.get("metadata", {})
        mapping = index.get("weight_map")
        require(
            isinstance(mapping, dict) and mapping and isinstance(metadata, dict),
            "invalid weight index",
        )
        declared = metadata.get("total_size")
        for name, file in mapping.items():
            require(
                isinstance(file, str) and file in entries and file != INDEX,
                "missing or unsafe indexed shard",
            )
            expected.setdefault(file, set()).add(name)
        require(set(names) == set(expected), "unindexed shard")
    else:
        require(
            len(names) == 1,
            "expected one standalone safetensors file or a complete index",
        )
    tensors, hashes = {}, {}
    unmatched = set() if sys.byteorder == "little" else {"host_byte_order"}
    total = count = 0
    for file in names:
        size, elements, hashes[file] = _read_shard(
            root, file, entries[file], expected.get(file), tensors, unmatched
        )
        total += size
        count += elements
    require(declared is None or declared == total, "offsets disagree with index total_size")
    require(entries == _inventory(root), "checkpoint changed during inspection")
    weights = (
        None
        if unmatched
        else _digest(
            [
                [name, t["shape"], "torch." + FORMATS[t["dtype"]][1], t["sha256"]]
                for name, t in sorted(tensors.items())
            ]
        )
    )
    return dict(
        index_sha256=index_sha,
        weights_sha256=weights,
        weights_unmatched=sorted(unmatched),
        shards_sha256=_digest(sorted(hashes.items())),
        shard_hashes=hashes,
        tensors=len(tensors),
        shards=len(hashes),
        total_bytes=total,
        parameter_count=count,
        dtypes=sorted({t["dtype"] for t in tensors.values()}),
        tensor_info=tensors,
    )


def inspect_weights(root: Path) -> dict:
    """Inspect one trusted, stable, local directory. Does not authenticate its contents."""
    require(not os.fspath(root).startswith(("//", "\\\\")), "expected a local checkpoint path")
    try:
        return _inspect(Path(os.path.abspath(root)))
    except (OSError, RecursionError, OverflowError) as error:
        raise ValueError("unreadable or invalid local checkpoint") from error

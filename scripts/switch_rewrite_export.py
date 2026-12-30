"""Read declared, hash-pinned local msprof task CSVs without exposing raw graph names."""

import csv
from decimal import Decimal, DecimalException, localcontext
import hashlib
import os
from pathlib import Path, PureWindowsPath
import re
import stat

import switch_profile as profile
import switch_weight_files as local
from switch_trial import digest, require
from switch_tuning import bound_sha

ms = profile.ms
_START = ("taskstart", "taskstarttime", "starttime", "start")
_DURATION = ("tasktime", "taskduration", "duration")
_STOP = ("taskstop", "taskstoptime", "taskend", "taskendtime", "endtime", "end", "stoptime", "stop")
_FLAGS = ("synthetic", "synthetictrace", "fixture", "simulated", "demo", "teaching")
_SCOPE = ("scope", "trainingscope", "mode", "source", "protocol")
_NONDEVICE = re.compile(
    r"(?<![a-z0-9])(?:synthetic|fixture|demo|simulated|teaching|cpu)(?![a-z0-9])", re.I
)
_NUMBER = re.compile(r"[+]?(?:[0-9]+(?:[.][0-9]*)?|[.][0-9]+)(?:[eE][+-]?[0-9]{1,3})?")


def _plain_file(path):
    for folder in reversed(path.parents):
        state = folder.lstat()
        require(stat.S_ISDIR(state.st_mode) and local._plain(state), "untrusted export directory")
    return local._identity(path.lstat())


def _path(root, name):
    require(type(name) is str and name.lower().endswith(".csv"), "expected relative CSV path")
    parts = name.split("/")
    require(
        all(
            part
            and part.isprintable()
            and part == part.strip().rstrip(".")
            and not set(part).intersection('<>:"\\|?*')
            and not PureWindowsPath(part).is_reserved()
            for part in parts
        ),
        "unsafe export path",
    )
    family = next((x for x in ms.FAMILIES if parts[-1].lower().startswith(x)), None)
    require(family is not None, "unsupported msprof CSV family")
    return root.joinpath(*parts), family


def _declare(root, files):
    require(
        isinstance(root, Path)
        and not str(root).startswith(("//", "\\\\"))
        and (not root.drive or root.is_absolute()),
        "local export directory required",
    )
    root = Path(os.path.abspath(root))
    require(type(files) is list and files, "declare every rank export")
    seen, ranks, families, declared = set(), set(), set(), []
    for rec in files:
        require(
            type(rec) is dict
            and rec.keys() == {"path", "sha256", "devices"}
            and bound_sha(rec["sha256"])
            and type(rec["devices"]) is list
            and rec["devices"]
            and (len(files) == 1 or len(rec["devices"]) == 1),
            "invalid or mixed rank file declarations",
        )
        path, family = _path(root, rec["path"])
        families.add(family)
        key = rec["path"].casefold()
        require(key not in seen and len(families) == 1, "reused path or mixed export families")
        seen.add(key)
        devices = {}
        for link in rec["devices"]:
            require(
                type(link) is dict
                and link.keys() == {"device", "rank", "idle"}
                and all(type(link[k]) is int and 0 <= link[k] < 2**31 for k in ("device", "rank"))
                and type(link["idle"]) is bool
                and link["device"] not in devices
                and link["rank"] not in ranks,
                "ambiguous device or repeated rank",
            )
            devices[link["device"]] = (link["rank"], link["idle"])
            ranks.add(link["rank"])
        hints = [
            int(m[1])
            for part in rec["path"].split("/")[:-1]
            if (m := re.fullmatch(r"msprof-rank([0-9]+)", part, re.I))
        ]
        require(
            not hints or hints == [rank for rank, _ in devices.values()],
            "directory rank disagrees with map",
        )
        declared.append((path, _plain_file(path), rec["sha256"], devices))
    require(ranks == set(range(len(ranks))), "missing or non-contiguous rank")
    return declared


def _one(headers, *names, required=False):
    require(sum(k in headers for k in names) <= 1, "ambiguous CSV columns")
    return ms.field(headers, *names, required=required)


def _clock(headers, names):
    matches = [key for key in headers for n in names if key in {n + u for u in ms.UNITS}]
    require(
        len(matches) <= 1 and not set(names).intersection(headers),
        "missing or ambiguous clock units",
    )
    return ms.time_field(headers, *names)


def _columns(header):
    keys = [ms.key(k) for k in header]
    require(keys and all(keys) and len(keys) == len(set(keys)), "empty or duplicate CSV columns")
    h = ms.headers(iter([header]))
    start, duration, stop = (_clock(h, keys) for keys in (_START, _DURATION, _STOP))
    require(start and (duration or stop), "missing clock or unsupported unit")
    # switch_profile provides an OP Type fallback named "name". Exclude that
    # synthetic alias when an actual kernel, op or task name is available.
    actual = {k: h[k] for k in keys}
    op = ms.field(h, "optype")
    name = _one(actual, "kernelname", "opname", "taskname", "name")
    require(name is not None or op is not None, "missing task identity")
    return dict(
        clock=(start, duration, stop),
        device=_one(h, "deviceid", "device", "rankid", "rank", required=True),
        kind=_one(h, "kerneltype", "tasktype", "type", required=True),
        name=name if name is not None else op,
        op=op,
        shapes=_one(h, "inputshapes", "inputshape"),
        dtype=_one(h, "inputdatatypes", "inputdatatype", "inputdtypes", "inputdtype"),
        flags=[h[k] for k in _FLAGS if k in h],
        scopes=[h[k] for k in _SCOPE if k in h],
        capture=[(k, h[k]) for k in ("runid", "captureid") if k in h],
    )


def _interval(row, clock):
    start, duration, stop = clock
    with localcontext() as ctx:
        ctx.prec = 120
        for col in clock:
            if col is None:
                continue
            text = row[col[0]].strip()
            if text.casefold() in ms.MISSING:
                continue
            require(len(text) <= 96 and _NUMBER.fullmatch(text), "invalid device timing")
            value = Decimal(text) * col[1]
            require(
                0 <= value < 2**63 and value == value.to_integral_value(),
                "time must be exact integer ns",
            )
        pair = profile._interval(row, start, duration, stop)
        require(pair and pair[0] < pair[1] < 2**63, "missing or nonpositive device timing")
        if stop and row[stop[0]].strip().lower() not in ms.MISSING:
            require(ms.ns(row, stop) == pair[1], "conflicting stop and duration")
        return pair


def _synthetic(row, columns):
    flags = {row[i].strip().casefold() for i in columns["flags"]}
    require(flags <= {"1", "true", "0", "false"}, "unknown synthetic flag")
    values = {f in ("1", "true") for f in flags}
    if any(_NONDEVICE.search(row[i]) for i in columns["scopes"]):
        values.add(True)
    require(len(values) <= 1, "conflicting synthetic flags")
    return True in values


def _metadata(row, cols, family, label, op):
    shape = dtype = None
    exact = ms.key(op or row[cols["name"]])
    norm = exact == "rmsnormgated" and label == "rms_norm_gated"
    silu = exact in {"silumul", "siluandmul"} and label.startswith("op_")
    part = exact in {"silu", "mul"} and label.startswith("op_")
    if family == "compute" and (norm or silu or part):
        if cols["shapes"] is not None and cols["dtype"] is not None:
            shape, dtype = profile._signature(
                row[cols["shapes"]], row[cols["dtype"]], norm=norm, unary=exact == "silu"
            )
        if silu and shape:
            label = "silu_mul"
        elif part:
            label = exact
        elif silu:
            return dict(canonical_label=label, shape=None, dtype=None, incomplete_gate=True)
    return dict(canonical_label=label, shape=list(shape) if shape else None, dtype=dtype)


def _lines(stream, hasher):
    # Hash exactly the bytes consumed by csv.reader, including BOM and CRLF.
    for i, raw in enumerate(stream):
        hasher.update(raw)
        yield raw.decode("utf-8-sig" if i == 0 else "utf-8")


def _read(path, identity, pin, devices, records, flags):
    hasher = hashlib.sha256()
    with local._reader(path, identity) as stream:
        reader = csv.reader(_lines(stream, hasher), strict=True)
        header = next(reader, [])
        cols = _columns(header)
        for row in reader:
            if not row:
                continue
            require(len(row) == len(header), "malformed task row")
            identity_tags = tuple((k, row[i].strip()) for k, i in cols["capture"])
            require(
                all(v.casefold() not in ms.MISSING for _, v in identity_tags),
                "missing export run identifier",
            )
            flags.add((_synthetic(row, cols), identity_tags))
            require(len(flags) == 1, "mixed synthetic provenance or capture identifiers")
            dev = ms.integer(row[cols["device"]])
            require(dev in devices, "unmapped exported device")
            rank, idle = devices[dev]
            name, kind = row[cols["name"]].strip(), row[cols["kind"]].strip()
            op = row[cols["op"]].strip() if cols["op"] is not None else ""
            if op.casefold() in ms.MISSING:
                op = ""
            if name.casefold() in ms.MISSING:
                name = op
            require(name and kind.casefold() not in ms.MISSING, "incomplete device task")
            family, label = ms.classify(name, kind, op)
            if family == "skip":
                continue
            require(not idle, "idle rank has device activity")
            a, b = _interval(row, cols["clock"])
            meta = _metadata(row, cols, family, label, op)
            records[rank].append(((a, b, family, label), meta))
    require(hasher.hexdigest() == pin, "msprof file SHA256 mismatch")
    for rank, idle in devices.values():
        require(idle or records[rank], "active rank missing device events")


def load(root, files, *, capture_id=None):
    """Load one all-device CSV or one local CSV per rank. Preserve raw clock domains."""
    records, flags, used = {}, set(), set()
    try:
        declared = _declare(root, files)
        manifest = digest(files)
        for path, identity, pin, devices in declared:
            for rank, _ in devices.values():
                records[rank] = []
            _read(path, identity, pin, devices, records, flags)
            if any(not idle for _, idle in devices.values()):
                require(pin not in used, "reused active rank export")
                used.add(pin)
        require(used and len(flags) == 1, "missing activity or mixed synthetic provenance")
        if capture_id is not None:
            tags = dict(next(iter(flags))[1])
            require(
                bound_sha(capture_id) and tags.get("captureid") == capture_id,
                "different or missing activation capture ID",
            )
        require(
            digest(files) == manifest
            and all(_plain_file(path) == identity for path, identity, _, _ in declared),
            "msprof file changed during collection",
        )
    except (OSError, csv.Error, UnicodeError, DecimalException) as exc:
        raise ValueError("unreadable or invalid local msprof CSV") from exc
    timelines, metadata = {}, {}
    for rank, rows in sorted(records.items()):
        rows.sort(key=lambda r: r[0])
        timelines[rank] = [event for event, _ in rows]
        metadata[rank] = [meta for _, meta in rows]
    return dict(
        timelines=timelines,
        metadata=metadata,
        files_sha256=manifest,
        idle_ranks=[r for r, v in timelines.items() if not v],
        synthetic=next(iter(flags))[0],
    )

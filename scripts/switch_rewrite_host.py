"""Verify explicit host/device dependencies for one checked fixed-batch group."""

from collections import defaultdict
import re

from switch_trial import require

_HOST = ("queue", "launch", "compile", "sync", "schedule")
_DEVICE = ("compute", "communication", "memory", "unknown")
_HOST_ID = re.compile(r"h[A-Za-z0-9_.-]{1,63}")
_DEVICE_ID = re.compile(r"d(0|[1-9][0-9]{0,18})_(0|[1-9][0-9]{0,18})")


def _ns(x):
    return type(x) is int and 0 <= x < 2**63


def _fields(row, names):
    require(type(row) is dict and row.keys() == set(names.split()), "unexpected dependency fields")


def _steps(group):
    """Index the verified slot and token commitments of each non-idle worker."""
    rows = group["requests"]
    require(type(rows) is list and rows and _ns(group["start_ns"]), "invalid group")
    for row in rows:
        require(
            _ns(row["end_ns"])
            and row["end_ns"] > group["start_ns"]
            and _ns(row["tokens"])
            and type(row["visible_ns"]) is list
            and len(row["visible_ns"]) == row["tokens"]
            and all(_ns(x) and group["start_ns"] <= x <= row["end_ns"] for x in row["visible_ns"]),
            "missing or invalid token clocks",
        )
    windows = {}
    last = defaultdict(int)
    covered = 0
    for rank, worker in enumerate(group["execution"]["ranks"]):
        require(_ns(worker["rank"]) and worker["rank"] == rank, "physical rank drift")
        committed = defaultdict(int)
        final = {}
        previous = group["start_ns"]
        for step, window in enumerate(worker["steps"]):
            begin, end = window["start_ns"], window["end_ns"]
            require(_ns(begin) and _ns(end) and previous <= begin < end, "invalid rank window")
            previous = end
            mask = 0
            for i, _, _, out in window["slots"]:
                require(
                    _ns(i) and i < len(rows) and not mask & (1 << i) and _ns(out),
                    "invalid step slot",
                )
                mask |= 1 << i
                row = rows[i]
                k = committed[i]
                require(
                    k + out <= row["tokens"]
                    and end <= row["end_ns"]
                    and all(end <= t for t in row["visible_ns"][k : k + out]),
                    "commit after token delivery",
                )
                committed[i] += out
                final[i] = step
            require(mask, "no participating requests")
            covered |= mask
            windows[rank, step] = (begin, end, mask)
        for i, step in final.items():
            require(committed[i] == rows[i]["tokens"], "incomplete worker commits")
            last[rank, step] |= 1 << i
    require(covered == (1 << len(rows)) - 1, "missing physical request assignment")
    return windows, last


def _events(record, devices, windows, begin, end):
    nodes, errors, owners = {}, {}, {}

    def add(row, deps, error):
        key = row["id"]
        a, b = row["start_ns"], row["end_ns"]
        require(
            _ns(a) and _ns(b) and begin <= a < b <= end and key not in nodes,
            "duplicate event or outside group",
        )
        require(
            type(deps) is list
            and all(type(x) is str for x in deps)
            and len(set(deps)) == len(deps),
            "invalid or duplicated dependency",
        )
        nodes[key] = dict(
            id=key, deps=deps.copy(), kind=row["kind"], start_ns=a - begin, end_ns=b - begin
        )
        errors[key] = error

    threads = defaultdict(list)
    require(type(record["host"]) is list and record["host"], "missing host events")
    for row in record["host"]:
        _fields(row, "id kind thread start_ns end_ns deps")
        require(
            type(row["id"]) is str
            and _HOST_ID.fullmatch(row["id"])
            and row["kind"] in _HOST
            and _ns(row["thread"]),
            "invalid host event",
        )
        add(row, row["deps"], 0)
        threads[row["thread"]].append((row["start_ns"], row["end_ns"]))
    for intervals in threads.values():
        intervals.sort()
        require(
            all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])), "overlapping host thread"
        )

    links = record["device_deps"]
    ordinals = defaultdict(list)
    require(type(links) is dict and type(devices) is list and devices, "missing device evidence")
    for row in devices:
        _fields(row, "id rank step kind label start_ns end_ns error_ns")
        key = row["id"]
        match = _DEVICE_ID.fullmatch(key) if type(key) is str else None
        rank, step, error = row["rank"], row["step"], row["error_ns"]
        require(
            match
            and _ns(rank)
            and int(match[1]) == rank
            and _ns(int(match[2]))
            and _ns(step)
            and (rank, step) in windows
            and _ns(error)
            and row["kind"] in _DEVICE
            and type(row["label"]) is str
            and row["label"].strip()
            and key in links,
            "unbound device identity, rank or step",
        )
        add(row, links[key], error)
        a, b, _ = windows[rank, step]
        require(
            a <= row["start_ns"] - error and row["end_ns"] + error <= b,
            "uncertain event outside rank step",
        )
        owners[key] = (rank, step)
        nodes[key]["label"] = row["label"]
        ordinals[rank].append((int(match[2]), row["start_ns"]))
    # Raw per-rank timelines are sorted. Clock conversion can round distinct
    # starts to the same host ns, but it cannot reverse their order.
    for stamps in ordinals.values():
        stamps.sort()
        require(
            all(a[1] <= b[1] for a, b in zip(stamps, stamps[1:])), "device index order drift"
        )
    require(
        links.keys() == owners.keys() and set(owners.values()) == windows.keys(),
        "incomplete device coverage",
    )
    return nodes, errors, owners


def _dependencies(nodes, errors, owners, windows):
    # Positive durations and the robust time inequality below prove that all
    # explicit edges go strictly forward in start time. Sorting adds no edges.
    ordered = sorted(nodes.values(), key=lambda x: (x["start_ns"], x["end_ns"], x["id"]))
    origins = {}
    launched = set()
    for node in ordered:
        key = node["id"]
        mask = 0
        for parent in node["deps"]:
            require(
                parent in origins
                and nodes[parent]["end_ns"] + errors[parent] <= node["start_ns"] - errors[key],
                "missing, cyclic or clock-ambiguous dependency",
            )
            mask |= origins[parent]
            if parent in launched:
                launched.add(key)
        if node["kind"] == "launch":
            launched.add(key)
        if key in owners:
            require(key in launched, "device without a launch path")
            mask |= windows[owners[key]][2]
        origins[key] = mask
    return ordered, origins


def _finish(group, finishes, nodes, errors, owners, windows, last, ordered, origins):
    """Reverse propagation uses one bit per request, including early exits."""
    require(
        type(finishes) is list and len(finishes) == len(group["requests"]),
        "missing request finishes",
    )
    targets = defaultdict(int)
    for i, links in enumerate(finishes):
        require(
            type(links) is list
            and links
            and all(type(x) is str and x in nodes for x in links)
            and len(set(links)) == len(links),
            "incomplete or duplicated finish dependencies",
        )
        deadline = group["requests"][i]["end_ns"] - group["start_ns"]
        for key in links:
            sources = windows[owners[key]][2] if key in owners else origins[key]
            require(
                sources & (1 << i) and nodes[key]["end_ns"] + errors[key] <= deadline,
                "finish without corresponding device work or after completion",
            )
            targets[key] |= 1 << i

    device_path = set(owners)
    reached = defaultdict(int)
    for node in reversed(ordered):
        key = node["id"]
        require(targets[key], "event outside all request finishes")
        if node["kind"] == "launch":
            require(key in device_path, "launch without device work")
        if key in owners:
            loc = owners[key]
            valid = targets[key] & windows[loc][2]
            require(valid, "device reaches no participating request")
            reached[loc] |= valid
        for parent in node["deps"]:
            targets[parent] |= targets[key]
            if key in device_path:
                device_path.add(parent)
    require(
        all(reached[loc] & mask == mask for loc, mask in last.items()),
        "finish missing a final worker step",
    )


def build(group, devices, record):
    """Link one verified execution and aligned device list to explicit host edges."""
    _fields(record, "group_index host device_deps finishes")
    require(
        _ns(record["group_index"]) and record["group_index"] == group["execution"]["group_index"],
        "dependency group index drift",
    )
    windows, last = _steps(group)
    end = max(r["end_ns"] for r in group["requests"])
    nodes, errors, owners = _events(record, devices, windows, group["start_ns"], end)
    ordered, origins = _dependencies(nodes, errors, owners, windows)
    _finish(group, record["finishes"], nodes, errors, owners, windows, last, ordered, origins)
    return ordered

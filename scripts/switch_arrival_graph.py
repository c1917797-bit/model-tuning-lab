"""Audit one synchronized mixed activation, with explicit edges per request."""

from collections import Counter, defaultdict

import switch_arrival_steps as steps
import switch_chain_bounds as paths
import switch_rewrite_host as host
from switch_trial import require


def _mask(slots, n):
    require(
        type(slots) is list
        and slots
        and all(host._ns(i) and i < n for i in slots)
        and slots == sorted(set(slots)),
        "missing, repeated or unknown host slots",
    )
    return sum(1 << i for i in slots)


def _windows(ranks):
    windows, prefill = {}, {}
    for rank in ranks:
        for i, step in enumerate(rank["steps"]):
            loc = rank["rank"], i
            mask = sum(1 << slot for slot, *_ in step["slots"])
            windows[loc] = step["start_ns"], step["end_ns"], mask
            prefill[loc] = sum(1 << slot for slot, n, _, _ in step["slots"] if n)
    return windows, prefill


def _edges(nodes, ordered, masks, owners):
    # A shared step is not a license to transfer another request's queue
    # to this request. A dependency must transport the *same* slot.
    launched = {}
    for node in ordered:
        key = node["id"]
        mask = masks[key]
        active = 0
        for parent in node["deps"]:
            require(masks[parent] & mask, "unrelated arrival dependency")
            active |= launched[parent]
        if node["kind"] == "queue":
            require(not (active & mask), "server queue follows a launch")
        launched[key] = mask if node["kind"] == "launch" else active & mask
        if key in owners:
            require(launched[key] == mask, "missing per-request CPU launch")
    downstream = defaultdict(int)
    for node in reversed(ordered):
        key = node["id"]
        if key in owners:
            downstream[key] |= masks[key]
        if node["kind"] in ("launch", "queue"):
            require(downstream[key] == masks[key], "unlinked launch or server queue")
        for parent in node["deps"]:
            downstream[parent] |= downstream[key] & masks[parent]


def _reach(links, deadlines, nodes, ordered, masks, errors):
    require(type(links) is list and len(links) == len(deadlines), "missing arrival endpoints")
    reached = defaultdict(int)
    for i, ends in enumerate(links):
        bit = 1 << i
        require(
            type(ends) is list
            and ends
            and all(
                type(k) is str
                and k in nodes
                and masks[k] & bit
                and nodes[k]["end_ns"] + errors[k] <= deadlines[i]
                for k in ends
            )
            and len(ends) == len(set(ends)),
            "unknown, unrelated or late arrival endpoint",
        )
        for key in ends:
            reached[key] |= bit
    for node in reversed(ordered):
        for parent in node["deps"]:
            reached[parent] |= reached[node["id"]] & masks[parent]
    return reached


def analyze(batch, devices, ordinal=None, *, projection=None):
    """Validate all request paths, then optionally project one dispatch-to-first DAG."""
    doc = batch["arrival_path"]
    rows = steps._ordered(batch["requests"])
    dispatch = [round(r["dispatch_ms"] * 1e6) for r in rows]
    first = [round((r["arrival_ms"] + r["first_ms"]) * 1e6) for r in rows]
    finish = [round((r["arrival_ms"] + r["end_ms"]) * 1e6) for r in rows]
    windows, prefill = _windows(batch["arrival_steps"]["ranks"])
    record = dict(host=[], device_deps=doc["device_deps"])
    masks = {}
    require(type(doc["host"]) is list, "missing arrival host events")
    for event in doc["host"]:
        host._fields(event, "id kind thread start_ns end_ns deps slots")
        mask = _mask(event["slots"], len(rows))
        require(
            type(event["id"]) is str
            and host._ns(event["start_ns"])
            and all(event["start_ns"] >= dispatch[i] for i in event["slots"]),
            "host event before dispatch",
        )
        masks[event["id"]] = mask
        record["host"].append({k: v for k, v in event.items() if k != "slots"})
    nodes, errors, owners = host._events(record, devices, windows, 0, max(finish))
    for k, loc in owners.items():
        masks[k] = windows[loc][2]
    ordered, _ = host._dependencies(nodes, errors, owners, windows)
    _edges(nodes, ordered, masks, owners)
    early = _reach(doc["first"], first, nodes, ordered, masks, errors)
    done = _reach(doc["finishes"], finish, nodes, ordered, masks, errors)
    for key in nodes:
        require(done[key] == masks[key], "missing request completion dependency")
        if key in owners:
            require(
                early[key] == prefill[owners[key]], "missing prefill or decode on first-token path"
            )
    if ordinal is None:
        return None
    require(host._ns(ordinal) and ordinal < len(rows), "invalid arrival ordinal")
    # Keep only verified ancestors. Unlinked time remains slack. A kernel
    # serving mixed slots is counted once for this request, not per token.
    bit = 1 << ordinal
    start = dispatch[ordinal]
    end = first[ordinal]
    selected = []
    error = 0
    labels = Counter()
    for node in ordered:
        key = node["id"]
        if not early[key] & bit:
            continue
        error += 2 * errors[key]
        step = dict(
            node,
            start_ns=node["start_ns"] - start,
            end_ns=node["end_ns"] - start,
            deps=[k for k in node["deps"] if early[k] & bit],
        )
        if step["kind"] == "compute":
            labels[step["label"]] += step["end_ns"] - step["start_ns"]
        else:
            step.pop("label", None)
        selected.append(step)
    result = paths.analyze(
        selected,
        end - start,
        error_ns=error,
        labels=sorted(labels, key=lambda k: (-labels[k], k))[:32],
    )
    result.update(
        labels_complete=len(labels) <= 32, counts=dict(Counter(r["kind"] for r in selected))
    )
    if projection is not None:
        projection.extend(selected)
    return result

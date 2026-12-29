"""Join two explicitly classified phases without borrowing another rank's shape."""

from switch_trial import require


def signature(profile, hot):
    single = hot.get("shape"), hot.get("dtype")
    if hot.get("label") != "rms_norm_gated" or any(single):
        return single
    phases = ("prefill", "decode")
    if set(profile.get("included_phases", ())) != set(phases):
        return single
    n = profile["expected_ranks"]
    signatures = {}
    for phase in phases:
        matches = [
            op
            for op in profile["phases"][phase]["hotspots"]
            if op["label"] == hot["label"] and op["family"] == "compute"
        ]
        if len(matches) != 1:
            return single
        op = matches[0]
        if (
            not op["shape"]
            or op["ranks"] != n
            or op["exclusive_fraction"] <= 0
            or len(op["task_segments"]) != n
            or not all(op["task_segments"])
        ):
            return single
        signatures[phase] = op
    pre, dec = signatures.values()
    if (
        pre["shape"] == dec["shape"]
        or not pre["dtype"]
        or pre["dtype"] != dec["dtype"]
        or hot["task_segments"]
        != [sum(pair) for pair in zip(pre["task_segments"], dec["task_segments"])]
    ):
        return single
    return {p: r["shape"] for p, r in signatures.items()}, pre["dtype"]


def choose(graph, source, shape, dtype):
    matches = [
        task
        for task in graph["generation_tasks"]
        if task["kind"] == "rms_norm_gated" and task["shape"] == shape and task["dtype"] == dtype
    ]
    require(
        len(matches) == 1 and len(graph["gaps"]) == 1 and graph["plan"] is not None,
        "missing reviewed phase-specific norm task",
    )
    chosen = matches[0]
    node = next(n for n in graph["nodes"] if n["id"] == chosen["node"])
    require(
        graph["source_sha256"] == source["sha256"] and node["line"] == source["line"],
        "phase source does not match critical path",
    )
    return chosen

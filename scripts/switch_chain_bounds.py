"""Critical-path ranges on a measured event DAG. No witness path is selected."""

from switch_trial import require


def _name(s):
    return type(s) is str and bool(s.strip())


def _graph(rows, span):
    require(type(rows) is list, "expected an event list")
    seen = set()
    for row in rows:
        require(
            type(row) is dict
            and _name(row.get("id"))
            and row["id"] not in seen
            and _name(row.get("kind"))
            and (row.get("label") is None or _name(row["label"]))
            and type(row.get("start_ns")) is int
            and type(row.get("end_ns")) is int
            and 0 <= row["start_ns"] < row["end_ns"] <= span,
            "duplicate or invalid event",
        )
        deps = row.get("deps")
        require(
            type(deps) is list and all(map(_name, deps)) and len(set(deps)) == len(deps),
            "invalid or repeated dependency",
        )
        seen.add(row["id"])
    # Positive durations and finish-before-start dependencies imply a strict
    # topological order by finish time. A cycle cannot pass this edge check.
    ordered = sorted(rows, key=lambda row: row["end_ns"])
    previous, parents, durations = {}, [], []
    for i, row in enumerate(ordered):
        require(
            all(
                dep in previous and ordered[previous[dep]]["end_ns"] <= row["start_ns"]
                for dep in row["deps"]
            ),
            "unknown, cyclic or overlapping dependency",
        )
        parents.append([previous[dep] for dep in row["deps"]])
        durations.append(row["end_ns"] - row["start_ns"])
        previous[row["id"]] = i
    return ordered, parents, durations


def _prefix(parents, durations):
    best = []
    for deps, dt in zip(parents, durations):
        best.append(dt + max((best[p] for p in deps), default=0))
    return best


def _corridor(parents, prefix, suffix, sinks, threshold):
    """Keep edges on paths at least as long as threshold, including all ties."""
    incoming = [
        [p for p in deps if prefix[p] + suffix[i] >= threshold] for i, deps in enumerate(parents)
    ]
    ends = [i for i in sinks if prefix[i] >= threshold]
    return incoming, ends


def _range(corridor, weights):
    incoming, ends = corridor
    lo, hi = [], []
    for deps, dt in zip(incoming, weights):
        if deps:
            lo.append(dt + min(lo[p] for p in deps))
            hi.append(dt + max(hi[p] for p in deps))
        else:
            lo.append(dt)
            hi.append(dt)
    return min((lo[i] for i in ends), default=0), max((hi[i] for i in ends), default=0)


def analyze(rows, span_ns, *, error_ns=0, labels=()):
    """Bound each kind and requested label over all longest dependency chains.

    error_ns must cover the summed duration error of *any subset* of a path.
    The caller verifies the edges, timing provenance and common window.
    """
    require(type(span_ns) is int and 0 < span_ns < 2**63, "invalid chain window")
    require(type(error_ns) is int and error_ns >= 0, "invalid path uncertainty")
    require(
        type(labels) in (tuple, list)
        and len(labels) <= 32
        and all(map(_name, labels))
        and len(set(labels)) == len(labels),
        "select up to 32 distinct labels",
    )
    ordered, parents, dt = _graph(rows, span_ns)
    prefix = _prefix(parents, dt)
    length = max(prefix, default=0)
    suffix = dt.copy()
    sinks = []
    for i in reversed(range(len(dt))):
        if suffix[i] == dt[i]:  # no positive-duration successor
            sinks.append(i)
        for p in parents[i]:
            suffix[p] = max(suffix[p], dt[p] + suffix[i])
    exact = _corridor(parents, prefix, suffix, sinks, length)
    # A true winner cannot trail by more than twice the per-path error.
    # Recombining these edges may include extra paths, so only widen bounds.
    near = _corridor(parents, prefix, suffix, sinks, length - 2 * error_ns) if error_ns else exact

    def measure(field, key):
        weights = [d if row.get(field) == key else 0 for row, d in zip(ordered, dt)]
        low, high = _range(exact, weights)
        possible_low, possible_high = _range(near, weights) if error_ns else (low, high)
        residual = _prefix(parents, (d - w for d, w in zip(dt, weights)))
        removable = length - max(residual, default=0)
        guaranteed = max(0, removable - 2 * error_ns)
        return dict(
            min_ns=low,
            max_ns=high,
            removable_ns=removable,
            removable_lower_ns=guaranteed,
            lower_ns=max(guaranteed, possible_low - error_ns),
            upper_ns=min(span_ns, possible_high + error_ns) if possible_high else 0,
        )

    kinds = {key: measure("kind", key) for key in sorted({row["kind"] for row in ordered})}
    by_label = {key: measure("label", key) for key in sorted(labels)}
    unknown = min(span_ns, span_ns - length + error_ns)
    dominant = "unknown"
    if kinds:
        top = max(kinds, key=lambda k: kinds[k]["lower_ns"])
        rival = max((v["upper_ns"] for k, v in kinds.items() if k != top), default=0)
        if kinds[top]["lower_ns"] > max(unknown, rival):
            dominant = top
    return dict(
        span_ns=span_ns,
        error_ns=error_ns,
        critical_ns=length,
        unattributed_ns=span_ns - length,
        unattributed_upper_ns=unknown,
        by_kind=kinds,
        by_label=by_label,
        dominant=dominant,
    )

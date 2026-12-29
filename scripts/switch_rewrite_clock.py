"""Attribute complete msprof events to verified steps on one rank. Offline only."""

from bisect import bisect_right

from switch_trial import require


SCHEMA = "switch-rewrite-clock/v1"
_M = 1_000_000  # All envelope calculations use millionths of a host ns.


def _ns(n):
    return type(n) is int and 0 <= n < 2**63


class _Clock:
    """Bounds on offset H(x)-x for every admissible monotone clock H."""

    def __init__(self, clock):
        require(
            type(clock) is dict
            and clock.get("schema") == SCHEMA
            and clock.keys() - {"event_error_ns"} == {"schema", "max_drift_ppm", "anchors"},
            "invalid clock schema",
        )
        self.rate = clock["max_drift_ppm"]
        self.error = clock.get("event_error_ns", 0)
        require(_ns(self.rate) and self.rate < _M and _ns(self.error), "invalid clock uncertainty")
        anchors = clock["anchors"]
        require(type(anchors) is list and len(anchors) >= 2, "need bracketing clock anchors")
        self.x, self.low, self.high = [], [], []
        prior_host = -1
        for row in anchors:
            require(
                type(row) is dict
                and row.keys() == {"device_ns", "host_ns", "error_ns"}
                and all(map(_ns, row.values())),
                "invalid clock anchor",
            )
            x, host, error = row["device_ns"], row["host_ns"], row["error_ns"]
            require((not self.x or x > self.x[-1]) and host > prior_host, "unordered clock anchors")
            prior_host = host
            self.x.append(x)
            self.low.append((host - x - error) * _M)
            self.high.append((host - x + error) * _M)
        # Propagate all constraints, including distant anchors behind noisy ones.
        n = len(anchors)
        for i in range(1, n):
            self._tighten(i, i - 1)
        for i in range(n - 2, -1, -1):
            self._tighten(i, i + 1)

    def _tighten(self, i, j):
        drift = self.rate * abs(self.x[i] - self.x[j])
        self.low[i] = max(self.low[i], self.low[j] - drift)
        self.high[i] = min(self.high[i], self.high[j] + drift)
        require(self.low[i] <= self.high[i], "inconsistent clock anchors and drift")

    def bounds(self, x):
        # The nearest tightened anchor on each side subsumes all farther ones.
        i = bisect_right(self.x, x)
        j, k = max(0, i - 1), min(i, len(self.x) - 1)
        left, right = self.rate * abs(x - self.x[j]), self.rate * abs(x - self.x[k])
        return (
            x * _M + max(self.low[j] - left, self.low[k] - right),
            x * _M + min(self.high[j] + left, self.high[k] + right),
        )

    def estimate(self, x, limits):
        """Round the pointwise envelope midpoint, then bound its endpoint error."""
        lo, hi = self.bounds(x) if self.error else limits
        stamp = (lo + hi + _M) // (2 * _M)
        if self.error:
            lo, hi = self.bounds(x - self.error)[0], self.bounds(x + self.error)[1]
        error = max(stamp * _M - lo, hi - stamp * _M)
        return stamp, (error + _M - 1) // _M


def _windows(steps, window):
    require(type(steps) is list, "missing rank steps")
    starts, ends = [], []
    for row in steps:
        require(
            type(row) is dict
            and row.keys() == {"start_ns", "end_ns", "slots"}
            and type(row["slots"]) is list
            and row["slots"]
            and _ns(row["start_ns"])
            and _ns(row["end_ns"])
            and (ends[-1] if ends else 0) <= row["start_ns"] < row["end_ns"],
            "invalid or overlapping rank steps",
        )
        starts.append(row["start_ns"])
        ends.append(row["end_ns"])
    if window is None:
        require(steps, "idle rank needs a group window")
        window = (starts[0], ends[-1])
    require(
        type(window) in (tuple, list)
        and len(window) == 2
        and all(map(_ns, window))
        and window[0] < window[1]
        and (not steps or (window[0] <= starts[0] and ends[-1] <= window[1])),
        "invalid group window or step outside group",
    )
    return starts, ends, window[0] * _M, window[1] * _M


def _scan(groups, events, clock, *, complete):
    require(type(events) in (list, tuple), "missing rank events")
    require(type(groups) in (list, tuple) and groups, "missing rank groups")
    starts, ends, owners, reports = [], [], [], []
    first = last = None
    for j, entry in enumerate(groups):
        require(type(entry) in (tuple, list) and len(entry) == 2, "invalid rank group")
        steps, window = entry
        require(not complete or window is not None, "need a full group window")
        a, b, left, right = _windows(steps, window)
        if first is None:
            first = left
        else:
            require(last <= left, "overlapping or unordered group windows")
        last = right
        starts.extend(a)
        ends.extend(b)
        owners.extend((j, i) for i in range(len(steps)))
        reports.append(
            dict(
                events=[[] for _ in steps],
                indices=[[] for _ in steps],
                outside=len(events),
                max_endpoint_error_ns=0,
            )
        )
    model = _Clock(clock)
    require(
        model.bounds(model.x[0])[1] <= first and last <= model.bounds(model.x[-1])[0],
        "clock anchors do not cover the full observation window",
    )
    for index, row in enumerate(events):
        require(
            type(row) in (tuple, list)
            and len(row) == 4
            and _ns(row[0])
            and _ns(row[1])
            and row[0] < row[1]
            and all(type(s) is str and s for s in row[2:]),
            f"invalid rank event {index}",
        )
        a, b, family, name = row
        left, right = a - model.error, b + model.error
        # For other groups, monotonicity alone suffices outside the anchor span.
        if right <= model.x[0] or left >= model.x[-1]:
            require(not complete, f"event {index} outside all groups")
            continue
        start_range, end_range = model.bounds(left), model.bounds(right)
        if end_range[1] <= first or start_range[0] >= last:
            require(not complete, f"event {index} outside all groups")
            continue
        i = bisect_right(starts, start_range[0] // _M) - 1
        require(
            i >= 0 and end_range[1] <= ends[i] * _M,
            f"event {index} not provably contained in one step",
        )
        require(a + model.error < b - model.error, f"event {index} duration uncertain")
        start, err_a = model.estimate(a, start_range)
        end, err_b = model.estimate(b, end_range)
        require(start < end, f"event {index} below host ns resolution")
        owner, step = owners[i]
        result = reports[owner]
        result["max_endpoint_error_ns"] = max(result["max_endpoint_error_ns"], err_a, err_b)
        result["events"][step].append((start, end, family, name))
        result["indices"][step].append(index)
        result["outside"] -= 1
    return reports


def audit_groups(groups, events, clock):
    """Scan all groups of one activation on one rank. Every event needs exactly one owner."""
    return _scan(groups, events, clock, complete=True)


def audit(steps, events, clock, *, window=None):
    """Return accepted estimates, original event indices and a conservative error in ns."""
    return _scan([(steps, window)], events, clock, complete=False)[0]


def align(steps, events, clock, *, window=None):
    """Return rank events grouped by step. Use audit to retain provenance and error bounds."""
    return audit(steps, events, clock, window=window)["events"]

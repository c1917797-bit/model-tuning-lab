"""Cross-rank unions for already verified scheduler windows and clock-aligned msprof tasks."""

from collections import Counter, defaultdict
import re

import switch_rewrite_timing as timing
from switch_trial import require


SCHEMA = "switch-rewrite-exposure/v2"
_PHASES = ("prefill", "decode", "mixed", "overlap")
_CLASSES = ("compute", "comm", "dma", "unknown")
_BUCKETS = tuple(k + "_ns" for k in _CLASSES) + ("overlap_ns", "unobserved_ns", "gap_ns")
_AXES = ("rank", "replica", "stage", "lane")
_COUNTS = (
    "groups",
    "wall_ns",
    "active_union_ns",
    "partially_observed_ns",
    "rank_steps",
    "taskless_steps",
)
_HOT = ("calls", "task_sum_ns", "label_only_ns", "exclusive_ns", "tp_solo_tail_ns")


def _bins(tp):
    return dict(
        buckets=dict.fromkeys(_BUCKETS, 0),
        tp_tail=dict.fromkeys(_BUCKETS, 0) if tp else None,
        tp_solo_tail=dict.fromkeys(_BUCKETS, 0) if tp else None,
    )


def _new(ranks, tp):
    rows = []
    for i, rank in enumerate(ranks):
        require(rank["rank"] == i, "unordered physical rank")
        rows.append(
            dict(**{k: rank[k] for k in _AXES}, buckets=dict.fromkeys(_BUCKETS, 0), hotspots={})
        )
    return dict(
        schema=SCHEMA,
        **dict.fromkeys(_COUNTS, 0),
        **_bins(tp),
        phases={k: _bins(tp) for k in _PHASES},
        logical_work=timing.empty_work(),
        ranks=rows,
        hotspots={},
    )


def _hot(row, label):
    data = row["hotspots"]
    if label not in data:
        data[label] = dict(family=label[0], name=label[1], **dict.fromkeys(_HOT, 0))
    return data[label]


def _finish(out):
    b = out["buckets"]
    require(
        sum(b.values()) == out["wall_ns"]
        and out["active_union_ns"] + b["gap_ns"] == out["wall_ns"],
        "inconsistent wall time",
    )
    out["task_union_ns"] = out["active_union_ns"] - b["unobserved_ns"]
    out["has_unknown"] = any(k[0] == "unknown" for k in out["hotspots"])
    out["hotspots"] = sorted(
        out["hotspots"].values(),
        key=lambda h: (
            -h["exclusive_ns"],
            -h["label_only_ns"],
            -h["task_sum_ns"],
            h["family"],
            h["name"],
        ),
    )
    for row in out["ranks"]:
        row["hotspots"] = sorted(
            row["hotspots"].values(), key=lambda h: (-h["task_sum_ns"], h["family"], h["name"])
        )
    return out


def _check_indices(values, size):
    require(
        isinstance(values, (dict, list, tuple))
        and len(values) == size
        and (not isinstance(values, dict) or all(type(k) is int and 0 <= k < size for k in values)),
        "incomplete or excess rank/step alignment",
    )


def _tails(ranks):
    """Match timing._tp, retaining the rank that actually owns the suffix."""
    peers = defaultdict(list)
    for r in ranks:
        for i, step in enumerate(r["steps"]):
            peers[r["replica"], r["stage"], i].append(
                (step["end_ns"], r["rank"], i, step["start_ns"])
            )
    starts = {}
    for entries in peers.values():
        if len(entries) < 2:
            continue
        entries.sort()
        end, r, i, start = entries[-1]
        previous = entries[-2][0]
        if previous < end:
            starts[r, i] = max(start, previous)
    return starts


def _events(ranks, aligned, out):
    _check_indices(aligned, len(ranks))
    suffix = _tails(ranks)
    events = []

    def interval(a, b, tag, value):
        events.extend(((a, r, tag, value, 1), (b, r, tag, value, -1)))

    for r, rank in enumerate(ranks):
        _check_indices(aligned[r], len(rank["steps"]))
        for i, step in enumerate(rank["steps"]):
            start, end = step["start_ns"], step["end_ns"]
            slots = step["slots"]
            inputs = sum(s[1] > 0 for s in slots)
            phase = "prefill" if inputs == len(slots) else ("mixed" if inputs else "decode")
            interval(start, end, "phase", phase)
            tail = suffix.get((r, i), end)
            if tail < end:
                interval(tail, end, "tail", None)
            tasks = aligned[r][i]
            require(type(tasks) in (tuple, list), "missing aligned tasks")
            out["rank_steps"] += 1
            out["taskless_steps"] += int(not tasks)
            for task in tasks:
                require(type(task) in (tuple, list) and len(task) == 4, "invalid aligned task")
                a, b, family, name = task
                require(
                    type(a) is int and type(b) is int and start <= a < b <= end,
                    "task outside its rank step",
                )
                require(
                    type(family) is str
                    and family in (*_CLASSES, "mixed", "other")
                    and type(name) is str
                    and re.fullmatch(r"[a-zA-Z0-9_]{1,128}", name),
                    "expected msprof device family and sanitized label",
                )
                if family in ("mixed", "other"):
                    family = "unknown"
                label = (family, name)
                interval(a, b, "task", label)
                # Clip ONLY the intersection with this task's own TP suffix.
                if b > tail:
                    interval(max(a, tail), b, "tail_task", family)
                for row in (out, out["ranks"][r]):
                    hot = _hot(row, label)
                    hot["calls"] += 1
                    hot["task_sum_ns"] += b - a
    return events


def _change(counts, key, delta):
    counts[key] += delta
    if not counts[key]:
        del counts[key]


def _bucket(families):
    if not families:
        return "unobserved_ns"
    if len(families) > 1:
        return "overlap_ns"
    return next(iter(families)) + "_ns"


class _Active:
    """Counters over the interval before the next endpoint, global or rank-local."""

    def __init__(self):
        self.labels = Counter()
        self.families = Counter()
        self.phases = Counter()
        self.tails = 0
        self.tail_families = Counter()

    def update(self, tag, value, delta):
        if tag == "task":
            _change(self.labels, value, delta)
            _change(self.families, value[0], delta)
        elif tag == "phase":
            _change(self.phases, value, delta)
        elif tag == "tail":
            self.tails += delta
        else:
            _change(self.tail_families, value, delta)

    def charge(self, dst, span, local=False):
        if not span:
            return
        if not self.phases:
            if not local:
                dst["buckets"]["gap_ns"] += span
            return
        key = _bucket(self.families)
        dst["buckets"][key] += span
        solo = sum(self.phases.values()) == 1
        if len(self.labels) == 1:
            label = next(iter(self.labels))
            hot = dst["hotspots"][label]
            hot["label_only_ns"] += span
            if solo and self.labels[label] == 1:
                hot["exclusive_ns"] += span
                if self.tails:
                    hot["tp_solo_tail_ns"] += span
        if local:
            return
        phase = next(iter(self.phases)) if len(self.phases) == 1 else "overlap"
        partition = dst["phases"][phase]
        partition["buckets"][key] += span
        if self.tails:
            tail_key = _bucket(self.tail_families)
            for view in (dst, partition):
                view["tp_tail"][tail_key] += span
                if solo:
                    view["tp_solo_tail"][tail_key] += span


def analyze(group, aligned):
    """Inputs must share one confirmed clock and be bound to the same group before this call."""
    sched = timing.analyze(group)
    require(sched["status"] == "complete", "verified rank evidence required")
    ranks = group["execution"]["ranks"]
    tp = sched["tp_tail_upper_ns"] is not None
    out = _new(ranks, tp)
    out.update(groups=1, wall_ns=sched["wall_ns"], active_union_ns=sched["active_union_ns"])
    out["logical_work"] = timing.logical_work(sched["phases"])
    events = _events(ranks, aligned, out)
    active = _Active()
    workers = [_Active() for _ in ranks]
    last = group["start_ns"]
    previous = [last] * len(ranks)
    busy = 0
    # Charge each rank only on its own endpoints. Concurrent events share a single wall slice.
    for t, i, tag, value, delta in sorted(events, key=lambda e: e[0]):
        worker = workers[i]
        worker.charge(out["ranks"][i], t - previous[i], local=True)
        if t > last:
            active.charge(out, t - last)
            if 0 < busy < sum(active.phases.values()):
                out["partially_observed_ns"] += t - last
        previous[i] = last = t
        was_busy = bool(worker.labels)
        worker.update(tag, value, delta)
        active.update(tag, value, delta)
        busy += int(bool(worker.labels)) - int(was_busy)
    active.charge(out, group["start_ns"] + out["wall_ns"] - last)
    if tp:
        require(
            sum(out["tp_tail"].values()) == sched["tp_tail_upper_ns"]
            and sum(out["tp_solo_tail"].values()) == sched["tp_solo_tail_ns"],
            "inconsistent TP suffix accounting",
        )
    for phase, row in out["phases"].items():
        expected = (
            sched["phase_overlap_ns"]
            if phase == "overlap"
            else sched["phases"][phase]["exclusive_ns"]
        )
        require(sum(row["buckets"].values()) == expected, "inconsistent phase accounting")
    return _finish(out)


def _merge(dst, src):
    for field in ("buckets", "tp_tail", "tp_solo_tail"):
        if field in dst and dst[field] is not None:
            for k in _BUCKETS:
                dst[field][k] += src[field][k]
    for item in src.get("hotspots", ()):
        row = _hot(dst, (item["family"], item["name"]))
        for k in _HOT:
            row[k] += item[k]


def aggregate(reports):
    """Sum disjoint verified groups of one arm. Keep every label until after reduction."""
    out = None
    for report in reports:
        require(report.get("schema") == SCHEMA, "different exposure schema")
        ranks = report["ranks"]
        tp = report["tp_tail"] is not None
        if out is None:
            out = _new(ranks, tp)
        require(
            len(ranks) == len(out["ranks"]) and tp == (out["tp_tail"] is not None),
            "different rank topology",
        )
        for dst, src in zip(out["ranks"], ranks):
            require(all(dst[k] == src[k] for k in _AXES), "physical rank mapping drift")
            _merge(dst, src)
        for key in _COUNTS:
            out[key] += report[key]
        # A concurrent phase overlap is a clock partition, never a fourth source of work.
        work = timing.logical_work(report.get("logical_work"))
        for phase, counts in work.items():
            for k, count in counts.items():
                out["logical_work"][phase][k] += count
        _merge(out, report)
        for phase in _PHASES:
            _merge(out["phases"][phase], report["phases"][phase])
    require(out is not None, "no aligned groups")
    return _finish(out)

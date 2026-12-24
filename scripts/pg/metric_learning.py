"""Synthesize and replay bounded metric expressions. No executable expressions or side effects."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import re

from .observations import digest, extract
from .procedural_graph import fingerprint, require

VERSION = "metric-graph/v1"


@dataclass(frozen=True)
class Report:
    scope: str
    run: str
    sha: str
    pairs: tuple
    issues: tuple


def report(scope, run, text):
    require(all(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", k) for k in (scope, run)),
            "use a short lowercase scope and run id")
    pairs, issues = extract(text)
    if len({p.name for p in pairs}) != len(pairs):
        issues.append([0, "multiple observations of one metric, split the report"])
    if not pairs:
        issues.append([0, "no supported measurements"])
    return Report(scope, run, digest(text), tuple(pairs), tuple(issues))


def label(p):
    if p.goal == "unknown":
        return "unresolved"
    if p.before == p.after:
        return "flat"
    return "improved" if (p.after > p.before) == (p.goal == "max") else "regressed"


def evaluate(inputs, pairs):
    """Minimum signed relative gain. Never offset a loss by a larger gain."""
    gains = []
    for name, unit, goal in inputs:
        p = pairs.get(name)
        if not p or p.unit != unit or p.goal not in (goal, "unknown") or p.before <= 0:
            return None
        sign = {"max": 1, "min": -1}[goal]
        gains.append(sign * (p.after - p.before) / p.before)
    return min(gains)


def route(value):
    if value is None:
        return "reconcile"
    return "risk" if value < 0 else "qualify" if value == 0 else "review_gain"


def verify_rule(rule, evidence):
    """Check each run independently with order comparisons, including a mixed loss."""
    from dataclasses import replace
    inputs = rule["inputs"]
    require(rule["op"] == "min_signed_gain" and 1 <= len(inputs) <= 2, "invalid expression")
    require(len({doc.sha for doc in evidence}) >= 2, "need a distinct replay")
    for doc in evidence:
        rows = {p.name: p for p in doc.pairs}
        signs = [label(rows[k]) for k, _, _ in inputs]
        expected = ("risk" if "regressed" in signs else
                    "qualify" if "flat" in signs else "review_gain")
        require(route(evaluate(inputs, rows)) == expected, "replay disagrees")
        for key, _, goal in inputs:
            # Even a regression in the non-limiting metric must reach risk.
            probe = {k: replace(rows[k], after=rows[k].before*(2 if g == "max" else .5))
                     for k, _, g in inputs}
            require(route(evaluate(inputs, probe)) == "review_gain", "missed gain")
            probe[key] = replace(rows[key], after=rows[key].before*(.5 if goal == "max" else 2))
            require(route(evaluate(inputs, probe)) == "risk", "masked loss")
            del probe[key]
            require(evaluate(inputs, probe) is None, "missing evidence accepted")


def learn(reports):
    require(len(reports) <= 128, "too many reports")
    semantics, samples, sources = defaultdict(set), defaultdict(list), {}
    for doc in sorted(reports, key=lambda x: (x.scope, x.run)):
        ident = doc.scope + "/" + doc.run
        require(ident not in sources, "duplicate run id")
        sources[ident] = doc.sha
        if doc.issues:
            continue
        eligible = []
        for p in doc.pairs:
            if p.goal != "unknown":
                semantics[doc.scope, p.name].add((p.unit, p.goal))
                if p.before > 0 and p.unit not in ("fraction", "match"):
                    eligible.append((p.name, p.unit, p.goal))
        require(len(eligible) <= 16, "split report by workload")
        for size in (1, 2):
            for inputs in combinations(sorted(eligible), size):
                samples[doc.scope, inputs].append(doc)
    rules, pending = {}, []
    for (scope, inputs), docs in sorted(samples.items()):
        selected, seen = [], set()
        for doc in docs:
            rows = {p.name: p for p in doc.pairs}
            values = [(k, rows[k].before, rows[k].after) for k, _, _ in inputs]
            # Neither a renamed copy nor a partly duplicated pair adds support.
            if not any(v in seen for v in values):
                selected.append(doc)
                seen.update(values)
        reason = None
        if any(len(semantics[scope, k]) != 1 for k, _, _ in inputs):
            reason = "conflicting unit or goal"
        elif len(selected) < 2:
            reason = "need another run"
        if reason:
            pending.append([scope, [k for k, _, _ in inputs], reason])
            continue
        rule = dict(scope=scope, inputs=[list(i) for i in inputs], op="min_signed_gain")
        verify_rule(rule, selected)
        key = fingerprint(rule)[:16]
        require(key not in rules, "rule collision")
        support = {}
        for d in selected:
            rows = {p.name: p for p in d.pairs}
            support[d.run] = dict(sha256=d.sha, lines=[rows[k].line for k, _, _ in inputs],
                                  result=route(evaluate(inputs, rows)))
        rules[key] = dict(**rule, support=support)
    require(len(rules) <= 256, "graph budget exceeded")
    return dict(schema=VERSION, rules=rules), pending


def check_transition(old, new):
    require(old["schema"] == new["schema"] == VERSION, "unknown graph")
    for key, rule in old["rules"].items():
        candidate = new["rules"].get(key)
        require(candidate and all(candidate.get(k) == v for k, v in rule.items() if k != "support"),
                "existing expression lost or changed")
        for run, receipt in rule["support"].items():
            require(candidate["support"].get(run) == receipt, "existing evidence changed")


def analyze(doc, graph):
    """Route new observations using only validated objectives within this scope."""
    rows = {p.name: p for p in doc.pairs}
    trace = []
    if not doc.issues:
        for key, rule in sorted(graph["rules"].items()):
            if rule["scope"] != doc.scope or not all(k in rows for k, _, _ in rule["inputs"]):
                continue
            gain = evaluate(rule["inputs"], rows)
            trace.append(dict(rule=key, gain_pct=None if gain is None else round(gain*100, 6),
                              route=route(gain)))
    labels = [dict(name=p.name, unit=p.unit, line=p.line, label=label(p)) for p in doc.pairs]
    covered = {k for t in trace for k, _, _ in graph["rules"][t["rule"]]["inputs"]}
    if any(p.unit == "match" and label(p) == "regressed" for p in doc.pairs):
        action = "stop_scale"
    elif any(t["route"] == "risk" for t in trace) or any(
            p.unit == "fraction" and label(p) == "regressed" for p in doc.pairs):
        action = "risk"
    elif doc.issues or not trace or set(rows) != covered or any(t["route"] == "reconcile" for t in trace):
        action = "reconcile"
    elif any(t["route"] == "qualify" for t in trace):
        action = "qualify"
    else:
        action = "review_gain"
    return dict(scope=doc.scope, run=doc.run, sha256=doc.sha, issues=doc.issues,
                observations=labels, trace=trace, action=action)

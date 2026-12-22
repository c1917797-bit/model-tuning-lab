"""Offline S72 address comparisons. Supply freshly reopened S69/S72 tuples.

Mapping equality is restricted to the common forward prefix and to the
covered rows. No physical identifiers, hash values or request data leave
this reader. Active write destinations do not describe all kernel reads.
"""
from collections import Counter
import json
import re

import compare64 as row
import read69 as tap


def need(ok, msg):
    if not ok:
        raise ValueError("maps72 " + msg)


def _check(side, candidate):
    view, cache, report, rows, calls = side
    info = cache["summary"]
    need(info["candidate"] is rows["candidate"] is candidate and
         info["owner"] == rows["owner"] == report["owner"] == view.arm["summary"]["owner"]
         and report["cache"] == info and report["row_checks"] == rows["summary"]
         and report["tap69"] == calls["summary"] and calls["rows"] is rows
         and rows["ranks"] == cache["ranks"] and info["ranks"] == 4
         and view.arm["layout"] == rows["layout"] and tap.digest(info["source"])
         and rows["source"] == info["source"], "detached arm")
    selected = row._select(rows["layout"])
    observed = tap.targets(rows)
    need(rows["selected"] == selected and all(list(r) == selected for r in rows["records"])
         and calls["selected"] == observed and len(calls["batches"]) == 4
         and all(list(r) == observed for r in calls["batches"])
         and tap._bound(calls["batches"]) == calls["seal"], "rank coverage")
    for r in range(4):
        for i in selected:
            rec = rows["records"][r][i]
            frame = rows["layout"][i]
            widths = tuple(x[2] for x in frame)
            prior = rows["ranks"][r][i].depths
            need(len(rec.indices) == 64 and set(rec.indices) == set(range(len(rec.groups)))
                 and rows["geometry"][r][i][1] == prior and len(prior) == len(frame),
                 "layer routing or prior depth")
            kinds = {}
            for layer, g in enumerate(rec.indices):
                kv = layer % 4 == 3
                need(type(g) is int and kinds.setdefault(g, kv) == kv, "mixed group")
            for g, group in enumerate(rec.groups):
                if kinds[g]:
                    need(len(group) == sum(widths) and all(type(x) is int and x >= 0 for x in group)
                         and len(set(group)) == len(group), "KV destinations")
                else:
                    need(len(group) == len(frame) and all(len(ids) == width and
                         type(p) is int and p == d and all(type(x) is int and x > 0 for x in ids)
                         for (ids, p), width, d in zip(group, widths, prior)), "SSM destinations")
                    need(len({x for ids, _ in group for x in ids}) == sum(widths), "SSM alias")
        for i in observed:
            pair = calls["batches"][r][i]
            need(len(pair) == 2, "tap layer count")
            for layer, call in zip(tap.LAYERS, pair):
                tap.validate_call(call, layer, rows["layout"][i], rows["records"][r][i], Counter())


class Stats:
    def __init__(self):
        self.n, self.diff, self.first = Counter(), Counter(), None

    def add(self, i, layer, rank, left, right):
        need(len(left) == len(right) > 0, "uneven ranges")
        self.n[layer] += len(left)
        if left == right:
            return
        for offset, (x, y) in enumerate(zip(left, right)):
            if x != y:
                self.diff[layer] += 1
                if self.first is None:
                    self.first = dict(step=i+1, layer=layer, rank=rank, offset=offset)

    def report(self):
        groups = {}
        for layer in sorted(self.n):
            groups.setdefault((self.n[layer], self.diff[layer]), []).append(layer)
        return dict(checked=sum(self.n.values()), different=sum(self.diff.values()),
                    first=self.first, equal_on_observed=(not self.diff if self.n else None),
                    per_layer=[dict(layers=v, checked=n, different=d)
                               for (n, d), v in groups.items()])


def _pair(x, y):
    a, b = x[3], y[3]
    end, stop = row._common(a, b)
    active = [i for i in a["selected"] if i < end]
    tapped = [i for i in x[4]["selected"] if i < end]
    need(active == [i for i in b["selected"] if i < end] and
         tapped == [i for i in y[4]["selected"] if i < end], "paired selection")
    stats = {k: Stats() for k in ("kv_slots", "gdn_ids", "gdn_prior", "effective_table",
                                  "table_dtype", "table_shape")}
    for i in active:
        for layer in range(64):
            for rank in range(4):
                u, v = (s["records"][rank][i] for s in (a, b))
                left, right = (rec.groups[rec.indices[layer]] for rec in (u, v))
                if layer % 4 == 3:
                    stats["kv_slots"].add(i, layer, rank, left, right)
                else:
                    stats["gdn_ids"].add(i, layer, rank,
                        [p for ids, _ in left for p in ids], [p for ids, _ in right for p in ids])
                    stats["gdn_prior"].add(i, layer, rank,
                        [d for _, d in left], [d for _, d in right])
    for i in tapped:
        for j, layer in enumerate(tap.LAYERS):
            for rank in range(4):
                p, q = (s[4]["batches"][rank][i][j] for s in (x, y))
                for key in ("table_dtype", "table_shape"):
                    stats[key].add(i, layer, rank, [p[key]], [q[key]])
                # tap hashes only the effective prefix of each slot's page table.
                stats["effective_table"].add(i, layer, rank,
                    [v["table"] for v in p["slots"]], [v["table"] for v in q["slots"]])
    fields = {k: v.report() for k, v in stats.items()}
    for key, allowed in (("kv_slots", 16), ("gdn_ids", 48), ("gdn_prior", 48),
                         ("effective_table", 2), ("table_dtype", 2), ("table_shape", 2)):
        covered = active if key in ("kv_slots", "gdn_ids", "gdn_prior") else tapped
        need(len(stats[key].n) == (allowed if covered else 0), "missing layer coverage")
    first = min((dict(v["first"], field=k) for k, v in fields.items() if v["first"]),
                key=lambda z: (z["step"], z["layer"], z["rank"], z["offset"]), default=None)
    return dict(prefix_steps=end, stop=stop, trajectory_steps=[len(s["layout"]) for s in (a, b)],
                coverage=dict(active_steps=len(active), tap_steps=[i+1 for i in tapped],
                              prefix_without_row_maps=end-len(active),
                              unpaired_active=[len(s["selected"])-len(active) for s in (a,b)],
                              unpaired_taps=[len(s[4]["selected"])-len(tapped) for s in (x,y)],
                              full_address_coverage=False),
                first=first, fields=fields)


def compare(a, b, r):
    """Return descriptive A/B, A/R, R/B observations, without a new verdict."""
    for side, candidate in ((a, False), (b, True), (r, False)):
        _check(side, candidate)
    need(len({s[3]["owner"] for s in (a, b, r)}) == 3 and
         a[3]["source"] == b[3]["source"] == r[3]["source"] and
         a[3]["names"] == b[3]["names"] == r[3]["names"], "independent owners")
    out = dict(A_B=_pair(a, b), A_R=_pair(a, r), R_B=_pair(r, b),
               formal=False, numerical_gate_passed=False, full_state_credit=False,
               timing_authorized=False, causal_attribution=False, kernel_reads_observed=False,
               units="Step one-based, layer/rank/offset zero-based. KV and GDN IDs count active "
                     "write rows. Prior counts slots and is already part of prefix eligibility. "
                     "Effective table counts active slot byte digests at L3/L11 only. "
                     "Table shape and dtype count calls. No claim outside paired observations.")
    need(not re.search("[0-9a-f]{64}", json.dumps(out, allow_nan=False)), "non-public field")
    return out

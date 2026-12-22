"""Read-only S60 Q32 audit of Mamba working-block transitions.

Run on the evidence host with the S60 copy of cache41 first on sys.path.
Call audit(owner/role, view.arm, data) after state60.reopen. No sampler
decision or cache receipt is modified. 'ok' concerns depth accounting only.
"""
from collections import Counter, namedtuple
from hashlib import sha256
import json
from pathlib import Path
import re


BLOCK = 896
LENGTH = 32768
Previous = namedtuple("Previous", "step start q slots depth emitted")
LOG = re.compile(r"\(Worker_TP(\d+)\s+pid=(\d+)\).*?Setting attention block size to (\d+) tokens\b")
TOTALS = ("requests", "spec_rows", "prior_mismatches", "explained_resets",
          "unexplained", "reset_requests", "spec_pairs", "slot_changes", "block_changes")
HIST = ("transitions", "reset_positions", "reset_slot_intersections")


def need(value, message):
    if not value:
        raise ValueError("depth62 " + message)


def _workers(raw, pids):
    text = re.sub(rb"\x1b\[[0-9;]*m", b"", raw).decode("utf-8", "replace")
    matches = []
    for line in text.splitlines():
        if "Setting attention block size" in line:
            m = LOG.search(line)
            need(m and line.count("Setting attention block size") == 1, "block size log")
            matches.append(tuple(map(int, m.groups())))
    need(len(pids) == len(set(pids)) == 4 and all(type(p) is int and p > 0 for p in pids)
         and sorted(matches) == [(i, pids[i], BLOCK) for i in range(4)],
         "block size or worker identity")


def _block(start, q):
    return (start + q - 1) // BLOCK


class _Scan:
    """Track requests by prompt identity, independent of changes in batch slots."""
    def __init__(self):
        self.last = {}
        self.counts = Counter()
        self.hist = {k: Counter() for k in HIST}
        self.problems = []
        self.resets = set()
        self.changed = []

    def add(self, step, slot, row, result, prior, sequence):
        key, start, q, draft = row
        slots, depth = sequence
        emitted, accepted, one, _, proposal = result
        # The raw count comes from the previous sampler result, never from
        # the previous cache depth or the width of an HTTP packet.
        need(type(emitted) is int and emitted == 1 + int(accepted is True)
             and ((draft == 0 and accepted is None and proposal is None)
                  or (draft == 1 and type(accepted) is bool and accepted == (one == proposal))),
             "sampler decision")
        prev = self.last.get(key)
        need(prior == (None if prev is None else (prev.step, prev.emitted)), "sampler history")
        if start < LENGTH:
            need(not depth and prev is None, "prefill after decode")
            if start + q < LENGTH:
                return
        else:
            need(prev is not None, "decode before final prefill")
        self.last[key] = Previous(step, start, q, tuple(slots), depth, emitted)
        if prev is None:
            return

        old = prev.emitted
        delta = start - (prev.start if prev.start >= LENGTH else LENGTH - 1)
        reasons = []
        if delta != old:
            reasons.append("cursor")
        if depth:
            self.counts["spec_rows"] += 1
            self.hist["transitions"][f"{old}->{depth}"] += 1
            mismatch = depth != old
            self.counts["prior_mismatches"] += int(mismatch)
            advance = _block(start, q) - _block(prev.start, prev.q)
            moved = prev.slots[0] != slots[0]
            if prev.depth:
                self.counts["spec_pairs"] += 1
                self.counts["slot_changes"] += int(moved)
                self.counts["block_changes"] += int(advance != 0)
                if moved != (advance != 0):
                    reasons.append("slot_block")
            # Only a one-block move between consecutive actual speculative
            # forwards can account for a 2 -> 1 disagreement. A new batch
            # index is irrelevant. No particular slot number is prescribed.
            move = (prev.depth > 0 and prev.step + 1 == step and prev.q == q == 2
                    and advance == 1 and moved and delta == old and depth == 1)
            if prev.depth and advance and not move:
                reasons.append("migration")
            if mismatch:
                if old == 2 and move and not reasons:
                    self.counts["explained_resets"] += 1
                    self.resets.add(key)
                    self.changed.append((step, slot))
                    self.hist["reset_positions"][f"{prev.start}->{start}"] += 1
                    shared = len(set(prev.slots).intersection(slots))
                    self.hist["reset_slot_intersections"][str(shared)] += 1
                else:
                    reasons.append("depth")
        if reasons:
            self.counts["unexplained"] += 1
            if len(self.problems) < 8:
                self.problems.append(dict(step=step, slot=slot, previous_step=prev.step,
                    previous_start=prev.start, start=start, prior_sample=old, actual=depth,
                    reasons=reasons))

    def report(self, rank):
        self.counts.update(requests=len(self.last), reset_requests=len(self.resets))
        return dict(rank=rank, first_unexplained=self.problems,
                    **{k: self.counts[k] for k in TOTALS},
                    **{k: dict(v) for k, v in self.hist.items()})


def _audit(c, root, arm, data):
    need(c.LENGTH == LENGTH and root.name in ("Aobs", "Bobs") and not root.is_symlink(),
         "Q32 S60 arm")
    summary, ranks = data["summary"], data["ranks"]
    frames, pids, pin = c._sampler(root, arm)
    contexts = list(c._contexts(frames))
    steps = len(contexts)
    candidate = root.name == "Bobs"
    need(summary["source"] == pin and summary["owner"] == root.parent.name
         and summary["candidate"] is candidate and summary["ranks"] == len(ranks) == 4
         and summary["steps"] == steps == len(frames) > 0
         and all(len(r) == steps for r in ranks), "source or inventory")
    _workers(c._file(root/"server.stdout"), pids)
    paths = c._inventory(root/"q38_cache41", "rank")
    need(set(summary["trace_sha256"]) == {p.name for p in paths}, "trace inventory")
    original, first, reports = Counter(), [], []
    reference = None
    for rank, path in enumerate(paths):
        raw = c._file(path)
        need(sha256(raw).hexdigest() == summary["trace_sha256"][path.name], "trace SHA")
        header, *lines = raw.splitlines()
        head = json.loads(header, object_pairs_hook=c._object)
        expected = dict(schema=41, source=pin, length=LENGTH, rank=rank, pid=pids[rank],
                        logical=rank, physical=rank+2, candidate=candidate)
        need(head == expected and all(type(head[k]) is type(v) for k, v in expected.items())
             and len(lines) == steps, "cache worker or step count")
        scan = _Scan()
        for step, (line, context) in enumerate(zip(lines, contexts), 1):
            record = json.loads(line, object_pairs_hook=c._object)
            # Recheck active slot widths, disjoint IDs, layout and all layer
            # digests against the unmodified cache41 result, not a copied summary.
            point = c._point(record, step, rank, context, original, first)
            need(point == ranks[rank][step-1], "reopened cache point")
            if rank:
                ref = ranks[0][step-1]
                need(ref.mode == point.mode, "dispatch")
                if ref.depths != point.depths:
                    original["rank_depth_mismatches"] += 1
            rows, _, prior = context
            results = frames[step-1]["results"]
            for slot, row in enumerate(rows):
                scan.add(step, slot, row, results[slot], prior[slot], record["sequence"][slot])
        item = scan.report(rank)
        need(item["requests"] == 34 and item["spec_rows"] > 0, "request coverage")
        if rank == 0:
            reference = scan.changed
        item["same_reset_locations"] = scan.changed == reference
        reports.append(item)

    prior_ok = not original["prior_mismatches"] and not original["rank_depth_mismatches"]
    need(dict(original) == summary["totals_over_ranks"] and first == summary["first_depth_mismatches"]
         and prior_ok is summary["prior_depth_exact"], "original depth verdict")
    totals = {k: sum(row[k] for row in reports) for k in TOTALS}
    for key in HIST:
        totals[key] = dict(sum((Counter(row[key]) for row in reports), Counter()))
    totals["rank_depth_mismatches"] = original["rank_depth_mismatches"]
    need(all(totals[k] == original[k] for k in ("spec_rows", "prior_mismatches")),
         "independent mismatch count")
    aligned = all(row["same_reset_locations"] for row in reports)
    ok = (aligned and totals["rank_depth_mismatches"] == totals["unexplained"] == 0
          and totals["explained_resets"] == totals["prior_mismatches"])
    return dict(ok=ok, owner=root.parent.name, candidate=candidate, block_size=BLOCK,
                prior_depth_exact=prior_ok, same_reset_locations=aligned, totals=totals,
                ranks=reports, diagnostic_only=True, depth_accounting_only=True)


def audit(root, arm, data):
    """Report depth accounting only. Reject corrupted or incomplete evidence."""
    import cache41
    try:
        return _audit(cache41, Path(root), arm, data)
    except (OSError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("depth62 invalid cache evidence") from exc

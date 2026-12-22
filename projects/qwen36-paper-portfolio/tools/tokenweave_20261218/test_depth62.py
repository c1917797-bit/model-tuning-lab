"""Local synthetic regressions for the S60 Mamba receipt reader."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cache41 as cache
import depth62 as d


def sample(n, draft=True):
    return [n, (n == 2) if draft else None, "a"*64, "b"*64,
            ("a" if n == 2 else "b")*64 if draft else None]


def logs():
    return "".join(f"\x1b[32m(Worker_TP{i} pid={100+i})\x1b[0m INFO 12-22 20:54:34 "
                   "[interface.py:933] Setting attention block size to 896 tokens to "
                   "ensure that attention page size is >= mamba page size.\n"
                   for i in reversed(range(4))).encode()


class Moves(unittest.TestCase):
    def read(self, before=33149, after=33151, old=2, depth=1, slots=(11, 12), step=9):
        x = d._Scan()
        x.last["key"] = d.Previous(8, before, 2, (10, 11), 1, old)
        x.add(step, 3, ("key", after, 2, 1), sample(1), (8, old), [list(slots), depth])
        return x.report(0)

    def test_last_query_position_selects_block(self):
        for start in (33149, 33150):
            with self.subTest(start=start):
                report = self.read(start, start+2)
                self.assertEqual(report["explained_resets"], 1)
                self.assertEqual(report["unexplained"], 0)
                self.assertEqual(report["transitions"], {"2->1": 1})
                self.assertEqual(report["reset_slot_intersections"], {"1": 1})
        self.assertEqual(d._block(33151, 2), 37)
        self.assertEqual(d._block(33151, 1), 36)

    def test_no_exception_without_joint_evidence(self):
        for change in (dict(before=33000, after=33002), dict(slots=(10, 12)),
                       dict(after=33152), dict(step=10), dict(depth=2),
                       dict(before=33000, after=33002, slots=(10, 11)),
                       dict(before=33000, after=33001, old=1, depth=2),
                       dict(before=33000, after=33002, depth=2)):
            with self.subTest(change=change):
                report = self.read(**change)
                self.assertEqual(report["explained_resets"], 0)
                self.assertEqual(report["unexplained"], 1)
        for n in (1, 2):
            with self.subTest(stable=n):
                stable = self.read(33000, 33000+n, old=n, depth=n, slots=(10, 11))
                self.assertEqual(stable["unexplained"], 0)
                self.assertEqual(stable["prior_mismatches"], 0)

    def test_worker_configuration(self):
        raw = logs()
        pids = list(range(100, 104))
        d._workers(raw, pids)
        for bad in (raw+raw, raw.replace(b"896", b"128", 1),
                    raw.replace(b"TP2", b"TP0"), raw.replace(b"pid=101", b"pid=201"),
                    raw.split(b"\n", 1)[1]):
            with self.assertRaises(ValueError):
                d._workers(bad, pids)


def fixture():
    """Only _sampler is doubled. Two sequences cross in adjacent batch slots.

    The other 32 sequences have only a final prefill row here so this fixture
    cannot pass by counting a fixed number of expected depth resets.
    """
    frames, sequences = [], []
    names = [cache._sha(str(i).encode()) for i in range(34)]
    for i, key in enumerate(names):
        frames.append(dict(step=i+1, rows=[[key, 32767, 1, 0]], results=[sample(1, False)]))
        sequences.append([[[i*4+1], 0]])
    for offset in range(194):
        rows, results, seq = [], [], []
        for i in (0, 1) if offset % 2 else (1, 0):
            start = 32768 + offset*2 - int(i == 1 and offset > 0)
            rows.append([names[i], start, 2, 1])
            results.append(sample(1 if i == 1 and offset == 0 else 2))
            first = i*4+1+int(offset >= 192)
            depth = 1 if offset in (0, 192) or (i == 1 and offset == 1) else 2
            seq.append([[first, first+1], depth])
        frames.append(dict(step=len(frames)+1, rows=rows, results=results))
        sequences.append(seq)
    return frames, sequences


def records(rank, candidate, frames, sequences):
    yield dict(schema=41, source="c"*64, length=d.LENGTH, rank=rank, pid=100+rank,
               logical=rank, physical=rank+2, candidate=candidate)
    for step, ((rows, layout, _), seq) in enumerate(zip(cache._contexts(frames), sequences), 1):
        decode = rows[0][1] >= d.LENGTH
        n = sum(q for _, _, q, _ in rows)
        slots = sum(len(ids) for ids, _ in seq)
        sizes = dict(k=n*512, v=n*512, ssm=slots*786432, conv=(slots+2*len(rows))*5120)
        states = [[i, k, sizes[k], "b"*64] for i, k in cache.LAYERS]
        yield dict(step=step, layout=layout, mode="FULL" if decode else "NONE", replay=int(decode),
                   page=896, slots="d"*64, shared_bases=0, active_bytes=sum(x[2] for x in states),
                   sequence=seq, metadata_groups=[int(i%4 == 3) for i in range(64)],
                   channels=2560, states=states)


class Reopen(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.base = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.frames, self.sequences = fixture()
        stack.enter_context(patch.object(cache, "LENGTH", d.LENGTH))
        stack.enter_context(patch.object(cache, "_sampler", return_value=(
            self.frames, list(range(100, 104)), "c"*64)))

    def stage(self, role, corrupt_rank=None):
        root = self.base/("owner-"+role)/role
        folder = root/"q38_cache41"
        folder.mkdir(parents=True)
        (root/"server.stdout").write_bytes(logs())
        for rank in range(4):
            seq = deepcopy(self.sequences)
            if rank == corrupt_rank:
                seq[-2][0][1] = 2
            with (folder/f"rank-{rank}.jsonl").open("xb") as out:
                for doc in records(rank, role == "Bobs", self.frames, seq):
                    out.write(json.dumps(doc, separators=(",", ":")).encode()+b"\n")
        return root, cache.audit(root, {})

    def test_raw_failure_intact_for_both_roles(self):
        for role in ("Aobs", "Bobs"):
            with self.subTest(role=role):
                root, old = self.stage(role)
                before = deepcopy(old["summary"])
                self.assertFalse(before["prior_depth_exact"])
                doc = d.audit(root, {}, old)
                self.assertEqual(old["summary"], before)
                self.assertIs(doc["ok"], True)
                self.assertIs(doc["prior_depth_exact"], False)
                self.assertEqual(doc["totals"]["prior_mismatches"], 8)
                self.assertEqual(doc["totals"]["explained_resets"], 8)
                self.assertEqual(doc["totals"]["reset_positions"], {"33149->33151": 4,
                                                                     "33150->33152": 4})
                self.assertEqual(doc["totals"]["spec_rows"], 4*2*194)
                self.assertEqual([r["reset_requests"] for r in doc["ranks"]], [2]*4)
                self.assertNotIn("b"*64, json.dumps(doc, allow_nan=False))

    def test_one_rank_missing_reset_fails(self):
        root, old = self.stage("Bobs", corrupt_rank=2)
        doc = d.audit(root, {}, old)
        self.assertIs(doc["ok"], False)
        self.assertFalse(doc["same_reset_locations"])
        self.assertEqual(doc["totals"]["rank_depth_mismatches"], 1)
        self.assertEqual(doc["ranks"][2]["unexplained"], 1)

    def test_digest_pid_and_summary_drift(self):
        root, old = self.stage("Aobs")
        path = root/"q38_cache41"/"rank-0.jsonl"
        with patch.dict(old["summary"], prior_depth_exact=True), self.assertRaises(ValueError):
            d.audit(root, {}, old)
        with patch.dict(old["summary"]["totals_over_ranks"], spec_rows=1), self.assertRaises(ValueError):
            d.audit(root, {}, old)
        path.write_bytes(path.read_bytes().replace(b'"pid":100', b'"pid":102', 1))
        with self.assertRaisesRegex(ValueError, "SHA"):
            d.audit(root, {}, old)
        old["summary"]["trace_sha256"][path.name] = cache._sha(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "worker"):
            d.audit(root, {}, old)


if __name__ == "__main__":
    unittest.main()

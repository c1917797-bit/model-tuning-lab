"""Synthetic CPU controls for the S64 post-forward evidence reader."""
from collections import namedtuple
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compare64 as c


def sha(v):
    return sha256(json.dumps(v).encode()).hexdigest()


def encode(v):
    return (json.dumps(v, separators=(",", ":"))+"\n").encode()


Point = namedtuple("Point", "layout mode depths states")
Event = namedtuple("Event", "step slot role accepted draft start length")
NAMES = {sha(n): n for n in sorted(c.NAMES)}
PROMPTS = list(NAMES)
X, Y = PROMPTS[:2]
P = c.Q+451
LAYOUT = [[[k, P-2, 2, 1] for k in PROMPTS[:32]],
          [[X, P, 2, 1], [Y, P, 2, 1]],
          [[Y, P+2, 2, 1], [X, P+1, 2, 1]]]


def paired():
    return dict(layout=LAYOUT, names=NAMES, outputs=[{}, {}, {}], drafts=[{}, {}, {}],
                decisions=[{}, {0: (453, False), 1: (453, True)}, {0: (455, True), 1: (454, False)}],
                following=[{}, {0: (2, 1), 1: (2, 0)}, {0: None, 1: None}])


def fixture(path, candidate, changes=(), edit=None, move=False):
    role = "Bobs" if candidate else "Aobs"
    root = path/role[0]/role
    (root/"q38_cache41").mkdir(parents=True)
    (root/"q38_row64").mkdir()
    pins, ranks = {}, []
    for r in range(4):
        header = dict(schema=41, rank=r, source=sha("source"), length=c.Q, logical=r, physical=2+r,
                      pid=101+r, candidate=candidate)
        body, trace = bytearray(encode(header)), bytearray()
        points = []
        for i, frame in enumerate(LAYOUT):
            layout = sha256(encode([x[:3] for x in frame]).rstrip()).hexdigest()
            seq, gids, kv = [], [], []
            base = 100 if candidate else 1000
            for key, start, q, _ in frame:
                slot = base+4*PROMPTS.index(key)+(500 if move and i == 2 and key == X else 0)
                depth = 2 if key == Y else 1
                seq.append([[slot, slot+1], depth])
                gids.append([[slot+80, slot+81], depth])
                kv.extend([slot+10*i, slot+10*i+1])
            groups = [seq, kv, gids]
            meta = [1 if layer % 4 == 3 else 2 if layer == 46 else 0 for layer in range(64)]
            states, parts = [], []
            for layer, kind in c.LAYERS:
                rows = [sha([layer, kind, frame[j][0], frame[j][1]+k])
                        for j, k in c._span(frame, kind)] if i else []
                for rank, at, ll, field, n in changes:
                    if (rank, at, ll, field) == (r, i, layer, kind):
                        rows[n] = sha("changed")
                parts.append(rows)
                states.append([layer, kind, c.SIZE[kind]*len(rows), sha(rows)])
            points.append(Point(layout, "FULL", tuple(d for _, d in seq),
                                b"".join(bytes.fromhex(s[-1]) for s in states)))
            common = dict(step=i+1, mode="FULL", layout=layout, replay=1, states=states)
            raw = dict(common, page=128, metadata_groups=meta, sequence=seq, slots=sha(groups))
            body.extend(encode(raw))
            if i:
                doc = dict(header, schema=64, **common, rows=parts, groups=groups)
                if edit and not r and i == 1:
                    edit(doc)
                if doc:
                    trace.extend(encode(doc))
        ranks.append(points)
        name = f"rank-{r}.jsonl"
        (root/"q38_cache41"/name).write_bytes(body)
        (root/"q38_row64"/name).write_bytes(trace)
        pins[name] = sha256(body).hexdigest()
    data = dict(summary=dict(owner=role[0], candidate=candidate, ranks=4, steps=3,
                             source=sha("source"), trace_sha256=pins), ranks=ranks)
    return root, dict(summary=dict(owner=role[0])), data, NAMES


class Reader(unittest.TestCase):
    def read(self, candidate, **kwargs):
        with tempfile.TemporaryDirectory() as td, patch.object(c, "_sampler", return_value=paired()):
            return c.audit(*fixture(Path(td), candidate, **kwargs))

    @classmethod
    def setUpClass(cls):
        cls.a = cls().read(False)

    def test_equal_with_physical_renumbering(self):
        b = self.read(True)
        out = c.compare(self.a, b)
        self.assertIs(out["exact"], True)
        self.assertEqual(out["paired_steps"], 2)
        self.assertEqual(out["paired_rows"], sum(b["summary"]["row_counts"].values()))
        self.assertIsNone(out["first"])
        self.assertNotRegex(json.dumps(out), r"[a-f0-9]{64}")

    def test_rejected_draft_and_accepted_current(self):
        b = self.read(True, changes=[(0, 1, 46, "ssm", 1), (3, 1, 46, "ssm", 2)])
        out = c.compare(self.a, b)
        self.assertIs(out["exact"], False)
        self.assertEqual(out["changed_rows"], 2)
        x, y = out["first_by_request"]
        self.assertEqual((x["request"], x["role"], x["rank"], x["layer"]),
                         ("request-00", "draft", 0, 46))
        self.assertEqual(x["A"]["next_slot"], 1)
        self.assertIs(x["A"]["accepted"], False)
        self.assertIs(x["A"]["state_expected"], False)
        self.assertIs(x["A"]["matches_next_depth_slot"], False)
        self.assertIsNone(x["A"]["read_observed"])
        self.assertIs(y["B"]["accepted"], True)
        self.assertIs(y["B"]["state_expected"], False)
        self.assertEqual(y["query_row"], 2)
        self.assertNotRegex(json.dumps(out), r"[a-f0-9]{64}")

    def test_accepted_draft_uses_second_slot_conditionally(self):
        b = self.read(True, changes=[(3, 1, 46, "ssm", 3)])
        d = c.compare(self.a, b)["first"]
        self.assertTrue(d["A"]["state_expected"] and d["A"]["matches_next_depth_slot"])
        self.assertEqual(d["A"]["next_depth"], 2)
        self.assertIsNone(d["A"]["read_observed"])

    def test_migration(self):
        b = self.read(True, changes=[(1, 1, 46, "ssm", 0)], move=True)
        d = c.compare(self.a, b)["first"]
        self.assertEqual(d["B"]["status"], "slot_move_or_depth_change")
        self.assertNotIn("matches_next_depth_slot", d["B"])
        self.assertTrue(d["A"]["matches_next_depth_slot"])

    def test_conv_history_and_kv(self):
        changes = [(0, 1, 12, "conv", 2), (0, 2, 12, "conv", 5),
                   (1, 1, 15, "k", 1), (2, 2, 15, "v", 1)]
        out = c.compare(self.a, self.read(True, changes=changes))
        self.assertEqual(out["changed_rows"], 4)
        d, h = out["first_by_step"]
        self.assertTrue(d["A"]["next_history_equal"] and d["B"]["next_history_equal"])
        self.assertEqual(d["request_byte_range"], [10240, 15360])
        self.assertEqual(h["request_byte_range"], [5120, 10240])
        self.assertEqual(h["role"], "history")
        self.assertIsNone(h["query_row"])
        self.assertEqual(out["first_by_field"]["k"]["A"]["status"], "kv_writes_only")
        self.assertEqual(out["first_by_field"]["v"]["B"]["status"], "request_finished")

    def test_forward_boundary(self):
        b = self.read(True, changes=[(0, 1, 46, "ssm", 0)])
        b["outputs"][1][X] = 123
        out = c.compare(self.a, b)
        self.assertEqual(out["paired_steps"], 1)
        self.assertEqual(out["changed_rows"], 1)
        self.assertFalse(out["first"]["B"]["next_paired"])
        b["drafts"][1][X] = sha("other")
        out = c.compare(self.a, b)
        self.assertEqual(out["paired_steps"], 0)
        self.assertFalse(out["exact"])
        self.assertIsNone(out["first"])
        self.assertEqual(out["stop"], {"field": "drafts", "step": 2})

    def test_malformed_or_detached_evidence(self):
        for edit in (lambda d: d.clear(), lambda d: d.update(step=3), lambda d: d.update(pid=0),
                     lambda d: d.update(schema=64.0), lambda d: d["states"][0].pop(),
                     lambda d: d["groups"][2][0][0].pop(), lambda d: d["rows"][3].pop(),
                     lambda d: d["rows"][7].__setitem__(1, "fake")):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.read(False, edit=edit)
        b = self.read(True, edit=lambda d: d["rows"][2].__setitem__(0, sha("orphan")))
        with self.assertRaisesRegex(ValueError, "whole-channel"):
            c.compare(self.a, b)

    def test_sampler_binding_and_preburst(self):
        frames, events = [], [[] for _ in NAMES]
        for batch in ((32,), (33,), tuple(range(32))):
            for p in range(512):
                start, q = (0, c.Q) if not p else (c.Q+p-1, 1)
                frames.append([[PROMPTS[j], start, q, 0] for j in batch])
                for slot, j in enumerate(batch):
                    events[j].append(Event(len(frames), slot, "direct" if p else "prefill",
                                           None, None, start, q))
        arm = dict(layout=frames, rows=[dict(ids=list(range(512))) for _ in NAMES], events=events)
        sam = c._sampler(arm, NAMES)
        self.assertEqual(sam["decisions"][-1][1], (512, None))
        self.assertEqual(sam["following"][-2][0], (len(frames)-1, 0))
        self.assertEqual(c._select([LAYOUT[1], *LAYOUT]), [2, 3])
        events[0][-1] = events[0][-1]._replace(slot=1)
        with self.assertRaises(ValueError):
            c._sampler(arm, NAMES)


if __name__ == "__main__":
    unittest.main()

"""S69 CPU fixtures. No target-host files, device calls, or timing claims."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import compare64 as c
import read69 as r
from test_compare64 import Point, NAMES, PROMPTS, encode, sha


def fixture(root, candidate=False, edit=None, changes=(), omit=False):
    role = "Bobs" if candidate else "Aobs"
    base = root/role[0]/role
    for folder in ("q38_tap69", "q38_cache41", "q38_row64"):
        (base/folder).mkdir(parents=True)
    order = PROMPTS[:11]+[PROMPTS[20], PROMPTS[12]]
    widths = list(r.WIDTHS)
    layout = [[[p, c.Q+490, 2, 1] for p in PROMPTS[:32]]]
    for i in range(3):
        layout.append([[p, c.Q+491+i, w, w-1] for p, w in zip(order, widths)])
    # Keep a matching FULL step between the two eager observations.
    sampler = dict(layout=layout, names=NAMES, outputs=[{} for _ in layout],
                   drafts=[{} for _ in layout], following=[{} for _ in layout],
                   decisions=[{j: (492+i, False if q == 2 else None)
                               for j, (_, _, q, _) in enumerate(frame)}
                              for i, frame in enumerate(layout)])
    ranks, pins = [], {}
    for rank in range(4):
        header = dict(schema=41, rank=rank, source=sha("source"), length=c.Q, logical=rank,
                      physical=2+rank, pid=111+rank, candidate=candidate)
        body, trace, taps = bytearray(encode(header)), bytearray(), bytearray()
        points = []
        for i, frame in enumerate(layout):
            layout_sha = sha256(encode([x[:3] for x in frame]).rstrip()).hexdigest()
            none = i in (1, 3)
            seq = [[[10+2*j+k for k in range(q)], 1] for j, (_, _, q, _) in enumerate(frame)]
            groups = [seq, list(range(sum(x[2] for x in frame)))]
            meta = [int(layer % 4 == 3) for layer in range(64)]
            states, parts = [], []
            for layer, kind in c.LAYERS:
                keys = [sha([layer, kind, i, j, k]) for j, k in c._span(frame, kind)] if i else []
                for worker, when, ll, field, pos in changes:
                    if (worker, when, ll, field) == (rank, i, layer, kind):
                        keys[pos] = sha("different")
                parts.append(keys)
                states.append([layer, kind, c.SIZE[kind]*len(keys), sha(keys)])
            mode = "NONE" if none else "FULL"
            points.append(Point(layout_sha, mode, (1,)*len(frame),
                                b"".join(bytes.fromhex(s[-1]) for s in states)))
            common = dict(step=i+1, mode=mode, layout=layout_sha, replay=int(not none))
            raw = dict(common, states=states, page=128, metadata_groups=meta,
                       sequence=seq, slots=sha(groups))
            body.extend(encode(raw))
            if i:
                trace.extend(encode(dict(header, schema=64, **common, states=states, rows=parts,
                                         groups=groups)))
            if not none:
                continue
            calls = []
            for layer in r.LAYERS:
                lengths = [p+q for _, p, q, _ in frame]
                slots = []
                for j, (n, width) in enumerate(zip(lengths, widths)):
                    fields = {}
                    for name in ("key", "value"):
                        ch = c.LAYERS.index((layer, name[0]))
                        fields[name] = dict(history=sha([name, n-width]), target=parts[ch][2*j],
                                            draft=parts[ch][2*j+1] if width == 2 else None)
                    slots.append(dict(slot=j, first=2*j, width=width, n=n, table=sha(["table", j]),
                                      query=[sha(["q", j, k]) for k in range(width)],
                                      score=[sha(["score", j, k]) for k in range(width)], **fields))
                calls.append(dict(layer=layer, score_calls=1, same_stream=True, operands_bound=True,
                                  returned_original=True, input_layout="TND", sparse_mode=3,
                                  num_heads=6, num_key_value_heads=1, block_size=128, scale=0.0625,
                                  actual_seq_lengths=list(r.CUMULATIVE), actual_seq_lengths_kv=lengths,
                                  mask_dtype="torch.bool", mask=sha("mask"), mask_shape=[2048, 2048],
                                  table_dtype="torch.int32", table_shape=[13, 260], slots=slots,
                                  versions=[[1, 0, 0, 0, 0] for _ in range(3)]))
            item = dict(header, schema=69, **common, calls=calls)
            if rank == 3 and i == 1 and edit:
                edit(item)
            if not (omit and rank == 3 and i == 3):
                taps.extend(encode(item))
        ranks.append(points)
        filename = f"rank-{rank}.jsonl"
        (base/"q38_cache41"/filename).write_bytes(body)
        (base/"q38_row64"/filename).write_bytes(trace)
        (base/"q38_tap69"/filename).write_bytes(taps)
        pins[filename] = sha256(body).hexdigest()
    data = dict(summary=dict(owner=role[0], candidate=candidate, ranks=4, steps=len(layout),
                             source=sha("source"), trace_sha256=pins), ranks=ranks)
    arm = dict(layout=layout, summary=dict(owner=role[0]))
    return base, arm, data, sampler


class Reader(unittest.TestCase):
    def read(self, candidate=True, after=None, **kwargs):
        with TemporaryDirectory() as td:
            base, arm, cache, sampler = fixture(Path(td), candidate, **kwargs)
            with patch.object(c, "_sampler", return_value=sampler):
                rows = c.audit(base, arm, cache, NAMES)
                if after:
                    after(base, rows)
                return r.audit(base, arm, cache, rows)

    @classmethod
    def setUpClass(cls):
        cls.a = cls().read(False)

    def test_equal_and_redaction(self):
        b = self.read()
        out = r.compare(self.a, b)
        self.assertTrue(out["exact"])
        self.assertEqual((out["prefix_steps"], out["paired_steps"]), (4, 2))
        self.assertEqual((out["compared_calls"], out["compared_scores"]), (16, 400))
        self.assertFalse(out["all_dependencies_observed"] or out["numerical_gate_passed"])
        self.assertEqual(out["by_step"][0]["focus"]["first_row"], 22)
        self.assertNotRegex(json.dumps(out), r"[a-f0-9]{64}")
        doc = deepcopy(b["summary"])
        self.assertEqual(len(doc.pop("trace_sha256")), 4)
        self.assertNotRegex(json.dumps(doc), r"[a-f0-9]{64}")
        self.assertEqual(doc["steps"], [2, 4])
        self.assertEqual(doc["active_rows_matched_to_postwrite_per_kv"], 400)

    def test_return_and_whole_batch_changes(self):
        def changed(doc):
            doc["calls"][0]["slots"][11]["score"][0] = sha("altered")
        out = r.compare(self.a, self.read(edit=changed))
        hit = out["first"]["score_same_visible_inputs"]
        self.assertEqual((hit["rank"], hit["request"], hit["layer"], hit["query_row"]),
                         (3, "request-20", 3, 22))
        self.assertFalse(out["exact"] or out["causal_attribution"])
        def other_slot(doc):
            changed(doc)
            doc["calls"][0]["slots"][12]["key"]["history"] = sha("remote slot")
            doc["calls"][0]["slots"][9]["query"][1] = sha("draft")
            doc["calls"][1]["mask"] = sha("mask2")
        out = r.compare(self.a, self.read(edit=other_slot))
        self.assertNotIn("score_same_visible_inputs", out["first"])
        self.assertEqual(out["changed_by_field"],
                         {"key_history": 1, "query": 1, "mask": 1, "score": 1})
        self.assertEqual(out["first"]["input"]["role"], "draft")
        self.assertNotRegex(json.dumps(out), r"[a-f0-9]{64}")

    def test_physical_mapping_and_missing_versions(self):
        def moved(doc):
            doc["calls"][0]["slots"][0]["table"] = sha("pages")
            for version in doc["calls"][1]["versions"]:
                version[0] = None
        b = self.read(edit=moved)
        self.assertEqual(b["summary"]["unreadable_versions"], {"query": 1})
        out = r.compare(self.a, b)
        self.assertEqual(set(out["first"]), {"table"})
        self.assertEqual(out["by_step"][0]["layers"][0]["same_logical_input_calls"], 4)
        self.assertFalse(out["exact"] or out["all_versions_readable"])

    def test_real_kv_link_and_prefix_boundary(self):
        b = self.read(changes=[(2, 1, 11, "k", 23), (2, 1, 11, "v", 24)])
        out = r.compare(self.a, b)
        self.assertEqual(out["changed_by_field"], {"key_draft": 1, "value_target": 1})
        self.assertEqual(out["first"]["input"]["query_row"], 23)
        b["rows"]["outputs"][1][PROMPTS[0]] = 10
        out = r.compare(self.a, b)
        self.assertEqual(out["paired_steps"], 1)
        self.assertFalse(out["full_pair_coverage"])
        b["rows"]["drafts"][1][PROMPTS[0]] = sha("different")
        out = r.compare(self.a, b)
        self.assertEqual(out["paired_steps"], 0)
        self.assertFalse(out["comparable"] or out["exact"] or out["first"])
        self.assertEqual(out["stop"], {"field": "drafts", "step": 2})

    def test_missing_and_modified_files(self):
        with self.assertRaises(ValueError):
            self.read(omit=True)
        for folder in ("q38_cache41", "q38_row64", "q38_tap69"):
            def corrupt(base, rows):
                path = base/folder/"rank-0.jsonl"
                path.write_bytes(path.read_bytes()+b"\n")
            with self.subTest(folder=folder), self.assertRaises(ValueError):
                self.read(after=corrupt)
        b = self.read()
        b["batches"][0][1][0]["slots"].pop()
        with self.assertRaisesRegex(ValueError, "coverage"):
            r.compare(self.a, b)
        with self.assertRaisesRegex(ValueError, "independent"):
            r.compare(self.a, self.a)

    def test_call_contract(self):
        data = deepcopy(self.a["batches"][0][1][0])
        rec = self.a["rows"]["records"][0][1]
        frame = self.a["rows"]["layout"][1]
        for edit in (lambda d: d.update(layer=11), lambda d: d.update(score_calls=True),
                     lambda d: d.update(same_stream=1), lambda d: d.update(operands_bound=False),
                     lambda d: d.update(returned_original=False), lambda d: d.update(scale=0.0624),
                     lambda d: d.update(mask_shape=[2048.0, 2048]),
                     lambda d: d.update(table_shape=[13, 259]),
                     lambda d: d["versions"][1].__setitem__(2, 9),
                     lambda d: d["actual_seq_lengths"].pop(),
                     lambda d: d["actual_seq_lengths_kv"].__setitem__(12, 0),
                     lambda d: d["slots"].pop(), lambda d: d["slots"][11].update(first=21),
                     lambda d: d["slots"][12]["query"].append(sha("unexpected")),
                     lambda d: d["slots"][12]["key"].update(draft=sha("unexpected")),
                     lambda d: d["slots"][11]["value"].update(target=sha("stale"))):
            doc = deepcopy(data)
            edit(doc)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                r.validate_call(doc, 3, frame, rec, r.Counter())

    def test_source_and_order(self):
        for edit in (lambda d: d.update(pid=111), lambda d: d.update(rank=0),
                     lambda d: d.update(candidate=False), lambda d: d.update(step=3),
                     lambda d: d.update(mode="FULL"), lambda d: d.update(replay=0.0),
                     lambda d: d["calls"].reverse()):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.read(edit=edit)


if __name__ == "__main__":
    unittest.main()

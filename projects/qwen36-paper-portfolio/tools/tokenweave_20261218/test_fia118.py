"""S118 offline causal endpoint, mapping, early-stop and audit checks."""
from copy import deepcopy
import json
from unittest import TestCase, main, mock

import fia118 as f
from test_fia112 import case


def fixture(count, errors=()):
    blocks, scores, ref = case(count, errors)
    for pair in blocks:
        for record in pair:
            record["proof"] = deepcopy([[[20, 40], [20, 40]]]*4)
            record.update(resource_arm=0, segments=f.segment(record["arm"]))
    return blocks, scores, ref


class TestSegmentation(TestCase):
    def test_all_endpoints(self):
        old, new = f.PLAN["sections"]
        self.assertEqual(old["endpoints_sha256"], new["endpoints_sha256"])
        self.assertEqual(new["actual_seq_lengths"], list(range(2, 23, 2))+[23, 24, 25])
        self.assertEqual(new["actual_seq_lengths_kv"][-3:], [33273, 33274, 33279])
        self.assertEqual(new["page_source"], list(range(12))+[11, 12])
        self.assertEqual(f.endpoints(new["page_source"], new["actual_seq_lengths"],
                                     new["actual_seq_lengths_kv"])[22:],
                         [[11, 33273], [11, 33274], [12, 33279]])
        self.assertIs(f.build().__globals__["block"], f.block)

    def test_live_mapping_with_fake_score(self):
        try:
            import torch as t
        except ImportError:
            self.skipTest("CPU PyTorch unavailable")
        table = t.arange(13*266, dtype=t.int32).reshape(13, 266)
        native = dict(f.s.base.KW, query=object(), key=object(), value=object(),
                      atten_mask=object(), block_table=table)
        before = table.clone()
        def fake(torch, op, body, live, values, main, side, arm):
            self.assertEqual(arm, 0)
            for k in ("query", "key", "value", "atten_mask"):
                self.assertIs(body[k], native[k])
            self.assertTrue(t.equal(body["block_table"], table[list(range(12))+[11, 12]]))
            self.assertEqual(body["actual_seq_lengths"][-3:], [23, 24, 25])
            return case()[0][0][0]
        with mock.patch.object(f.s, "block", side_effect=fake):
            record = f.block(t, None, native, None, [], None, None, 1)
        self.assertEqual(record["arm"], 1)
        self.assertEqual(record["resource_arm"], 0)
        self.assertEqual(record["segments"], f.segment(1))
        self.assertTrue(t.equal(before, table))
        self.assertTrue(f.prepare(t, native, 0)["block_table"] is table)
        with self.assertRaises(ValueError):
            f.prepare(t, dict(native, actual_seq_lengths_kv=[1]*13), 1)

    def test_stage_one_rejection(self):
        for arm in (0, 1):
            result = f.summarize(*fixture(1, [(0, arm, 0), (0, arm, 67)]))
            self.assertFalse(result["first_block_exact"])
            self.assertFalse(result["candidate_screen_exact"])
            self.assertTrue(result["stopped_early"])
            report = result["first_block"][("native", "split")[arm]]
            self.assertEqual(report, dict(changed_calls=2, changed_words=1018, changed_rows=[22, 23]))

    def test_extension_and_no_partial_pass(self):
        for args in (fixture(1), fixture(2, [(0, 0, 0)]), fixture(4, [(1, 1, 0)])):
            with self.assertRaisesRegex(ValueError, "early stop"):
                f.summarize(*args)
        result = f.summarize(*fixture(3, [(2, 1, 38)]))
        self.assertTrue(result["first_block_exact"])
        self.assertFalse(result["candidate_screen_exact"])
        result = f.summarize(*fixture(128, [(2, 0, 7)]))
        self.assertTrue(result["candidate_screen_exact"])
        self.assertFalse(result["exact"])
        self.assertTrue(result["native_drift"])
        self.assertFalse(result["numerical_gate_passed"])

    def test_bound_receipt(self):
        blocks, scores, ref = fixture(128)
        summary = f.summarize(blocks, scores, ref)
        self.assertEqual(summary["split"]["calls"], 8704)
        self.assertTrue(summary["exact"])
        self.assertFalse(summary["performance_credit"])
        d = dict(rank=2, physical=4, logical=0, manifest=f.s.CAPTURE[2], owner=f.s.OWNER,
                 role="Aobs", layer=3, step=824, kv_rows=2*sum(f.s.base.LENGTHS),
                 reference=ref, blocks=blocks, scores=scores, source=f.source(), sources=f.PINS,
                 plan=f.PLAN, args=f.s.base.KW, args_sha256=f.s.args_digest(), torch="cpu",
                 torch_npu="2.10.0.post7", summary=summary)
        self.assertEqual(f.audit(json.loads(json.dumps(d))), summary)
        d["blocks"][0][1]["segments"]["actual_seq_lengths_kv"][-3] += 1
        with self.assertRaisesRegex(ValueError, "segment proof"):
            f.audit(d)


if __name__ == "__main__":
    main()

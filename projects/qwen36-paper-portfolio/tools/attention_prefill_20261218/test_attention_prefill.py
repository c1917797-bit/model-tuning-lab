"""CPU contract tests with an out-writing fake. No NPU or package changes."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import torch
import attention_prefill as p
import audit_attention_prefill as audit


class Attention(unittest.TestCase):
    def setUp(self):
        self.q = torch.zeros((6, 6, 256), dtype=torch.bfloat16)
        self.dest = torch.full_like(self.q, 9)
        self.k, self.v = (torch.zeros((2, 128, 256), dtype=torch.bfloat16) for _ in range(2))
        self.table = torch.tensor([[0], [1]], dtype=torch.int32)
        self.meta = NS(actual_seq_lengths_q=[2, 5], num_actual_tokens=5, attn_state="mixed",
                       num_decodes=1, num_prefills=1, attn_mask=torch.ones((8, 8), dtype=torch.bool))
        self.layer = NS(num_heads=6, num_kv_heads=1, scale=0.0625,
                        _get_fia_params=lambda *args: (self.k, self.v, 128, self.table, [120, 124]))
        self.events = []
        self.ops = Mock()
        self.ops._npu_fused_infer_attention_score_get_max_workspace.return_value = torch.empty(8)
        self.ops.npu_fused_infer_attention_score.out.side_effect = self.out
        self.native = Mock(side_effect=self.original)

    def original(self):
        self.dest[:5].zero_()
        return self.dest

    def out(self, **kw):
        self.assertIs(kw["key"], self.k)
        self.assertIs(kw["value"], self.v)
        self.assertIs(kw["block_table"], self.table)
        self.assertIs(kw["atten_mask"], self.meta.attn_mask)
        self.assertEqual(kw["actual_seq_lengths"], [2, 5])
        self.assertEqual(kw["actual_seq_lengths_kv"], [120, 124])
        self.assertEqual(kw["sparse_mode"], 3)
        self.assertEqual(kw["input_layout"], "TND")
        kw["out"][0].zero_()
        return tuple(kw["out"])

    def apply(self, probe):
        return probe.invoke(self.layer, self.q, None, None, self.meta, self.dest, None, self.native)

    def test_direct_single_score_and_untouched_tail(self):
        result = self.apply(p.Probe("direct", torch, self.ops, self.events.append))
        self.assertIs(result, self.dest)
        self.assertTrue(torch.all(result[:5] == 0) and torch.all(result[5] == 9))
        self.native.assert_not_called()
        self.ops.npu_fused_infer_attention_score.out.assert_called_once()
        self.assertEqual(self.events[0]["bf16_words"], 7680)

    def test_shadow_original_is_retained_and_sampled_once_per_phase(self):
        probe = p.Probe("shadow", torch, self.ops, self.events.append)
        self.apply(probe)
        self.apply(probe)
        self.meta.num_decodes = 0
        self.apply(probe)
        self.assertEqual(self.native.call_count, 3)
        self.assertEqual([e["phase"] for e in self.events], ["mixed", "prefill"])
        self.assertTrue(all(e["exact"] for e in self.events))

    def test_reject_signed_zero_and_address_change(self):
        def faulty(**kw):
            x, lse = self.out(**kw)
            x[0, 0, 0] = -0.0
            return x, lse
        self.ops.npu_fused_infer_attention_score.out.side_effect = faulty
        with self.assertRaisesRegex(RuntimeError, "bits differ"):
            self.apply(p.Probe("shadow", torch, self.ops, self.events.append))
        self.assertFalse(self.events[-1]["exact"])
        self.ops.npu_fused_infer_attention_score.out.side_effect = lambda **kw: (self.dest.clone()[:5], None)
        with self.assertRaisesRegex(RuntimeError, "out buffer"):
            self.apply(p.Probe("direct", torch, self.ops, self.events.append))

    def test_alias_or_padding_falls_back(self):
        probe = p.Probe("direct", torch, self.ops, self.events.append)
        self.meta.num_actual_tokens = 4
        self.apply(probe)
        self.meta.num_actual_tokens = 5
        self.q = self.dest
        self.apply(probe)
        self.assertEqual(self.native.call_count, 2)
        self.ops.npu_fused_infer_attention_score.out.assert_not_called()

    def test_require_mixed_activation_and_source_identity(self):
        self.apply(p.Probe("shadow", torch, self.ops, self.events.append))
        logs = [dict(rank=2, event="init", mode="shadow", plugin_sha="123",
                     backend_sha=p.BACKEND_SHA, adaptor_sha=p.ADAPTOR_SHA),
                dict(rank=2, **self.events[0])]
        self.assertEqual(audit.check(logs, 2, "shadow", "123"), [("mixed", 1, 1, 5, 124, 128)])
        with self.assertRaises(RuntimeError):
            audit.check(logs, 2, "shadow", "changed")
        with self.assertRaises(RuntimeError):
            audit.check(logs[:1], 2, "shadow", "123")
        logs[1]["exact"] = False
        with self.assertRaises(RuntimeError):
            audit.check(logs, 2, "shadow", "123")

    def test_verify_every_mixed_call(self):
        self.native.side_effect = lambda scratch: scratch.zero_()
        probe = p.Probe("verify", torch, self.ops, self.events.append)
        for i in range(16):
            self.assertIs(self.apply(probe), self.dest)
        self.assertEqual(self.native.call_count, 16)
        logs = [dict(rank=2, event="init", mode="verify", plugin_sha="123",
                     backend_sha=p.BACKEND_SHA, adaptor_sha=p.ADAPTOR_SHA)]
        logs.extend(dict(rank=2, **e) for e in self.events)
        self.assertEqual(len(audit.check(logs, 2, "verify", "123")), 16)
        with self.assertRaises(RuntimeError):
            audit.check(logs[:-1], 2, "verify", "123")

    def test_independent_server_gap(self):
        frame = ("Iteration({}): 1 context requests, 3 context tokens, "
                 "1 generation requests, 2 generation tokens, iteration elapsed time: 0.1 ms\n")
        events = [("mixed", 1, 1, 5, 124, 128)]*16
        self.assertEqual(audit.check_server(frame.format(1), events), 1)
        with self.assertRaises(RuntimeError):
            audit.check_server(frame.format(1)+frame.format(2), events)


if __name__ == "__main__":
    unittest.main()

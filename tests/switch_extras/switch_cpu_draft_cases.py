"""Use real local Qwen3 forwards, then challenge the private records and cache checks."""

from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


class CpuDraft(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        cls.addClassCleanup(sys.path.pop, 0)
        import switch_cpu_draft
        import switch_draft_trace

        cls.cpu = switch_cpu_draft
        cls.trace = switch_draft_trace
        # Observe both calls without bypassing the actual raw-record validator.
        with patch.object(cls.trace, "summarize_run", wraps=cls.trace.summarize_run) as summarize:
            cls.report = cls.cpu.diagnose()
        cls.calls = summarize.call_args_list

    def test_exact_native_and_draft_match_despite_rejection_and_final_truncation(self):
        self.assertEqual(len(self.calls), 2)
        long, short = self.report["cases"]
        self.assertEqual([r["accepted"] for r in long["rounds"]], [1, 3, 0, 2])
        self.assertEqual([r["emitted"] for r in long["rounds"]], [2, 4, 1, 2])
        self.assertEqual([r["rollback"] for r in long["rounds"]], [2, 0, 3, 1])
        self.assertEqual(
            [r["decision"] for r in long["rounds"]], ["correction", "bonus", "correction", "limit"]
        )
        self.assertEqual(
            short["rounds"], [dict(decision="limit", accepted=1, emitted=1, rollback=2, verified=1)]
        )
        for case, call in zip((long, short), self.calls):
            run = self.trace.summarize_run(*call.args, **call.kwargs)
            self.assertEqual(run, case["timing_diagnostic_only"])
            self.assertTrue(case["output_matches"])
            self.assertEqual(case["output_tokens"], 1 + sum(r["emitted"] for r in case["rounds"]))
            self.assertEqual(case["kv_tensors_checked"], 10 * len(case["rounds"]))
            self.assertLessEqual(case["max_kv_abs"], 1e-5)
            self.assertEqual(case["answer_sha256"], call.kwargs["reference"][0]["answer_sha256"])

    def test_actual_raw_trace_rejects_bad_rollback_wrong_output_and_extra_bonus(self):
        for index, field in ((0, "rollback"), (0, "emitted"), (1, "extra"), (1, "vocab")):
            call = self.calls[index]
            raw = deepcopy(call.args[0])
            row = raw["treatment"]["requests"][0]["rounds"][-1]
            if field == "rollback":
                row[field] = 0
            elif field == "emitted":
                row[field][-1] ^= 1
            elif field == "vocab":
                # The last proposal lies beyond the output limit. It must still be in-vocabulary.
                row["draft"][-1] = self.report["runtime"]["config"]["vocab_size"]
            else:
                row["emitted"].append(row["draft"][1])
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.trace.summarize_run(raw, **call.kwargs)

    def test_post_rejection_recompute_checks_both_caches_and_the_discarded_branch(self):
        with self.cpu._models() as (target, draft, _):
            request, output, states = self.cpu._request(10, target, draft)
            rounds = request["rounds"]
            rejected = next(i for i, r in enumerate(rounds) if r["accepted"] == 0)
            for side in (0, 1):
                wrong = list(states)
                pair = list(states[rejected])
                tensors = list(pair[side])
                tensors[-1] = tensors[-1] + 0.1
                pair[side] = tensors
                wrong[rejected] = pair
                with self.subTest(side=side), self.assertRaisesRegex(ValueError, "KV differs"):
                    self.cpu._recompute(target, draft, output, rounds, wrong)
            # A discarded prediction cannot change output, but it must still be authentic.
            rounds[rejected]["verified"][-1] ^= 1
            with self.assertRaisesRegex(ValueError, "verification drift"):
                self.cpu._recompute(target, draft, output, rounds, states)

    def test_redacted_offline_report_and_restore_on_exception(self):
        import torch

        self.assertEqual(self.report["scope"], "offline")
        runtime = self.report["runtime"]
        self.assertEqual((runtime["device"], runtime["threads"]), ("cpu", 1))
        self.assertNotEqual(runtime["draft_weights_sha256"], runtime["target_weights_sha256"])
        for key in (
            "checkpoint_validated",
            "production_mtp_validated",
            "service_evidence",
            "deployment_permitted",
        ):
            self.assertIs(self.report[key], False)
        output = json.dumps(self.report, allow_nan=False)
        for raw in ('"steps"', '"first_token"', '"requests"', '"draft"', '"token"', '"end_ns"'):
            self.assertNotIn(raw, output)
        self.assertNotIn(json.dumps(self.cpu._PROMPT), output)
        state = torch.get_rng_state()
        threads = torch.get_num_threads()
        environment = {k: os.environ.get(k) for k in self.cpu._OFFLINE}
        with self.assertRaisesRegex(ValueError, "interrupt"), self.cpu._models():
            self.assertEqual(torch.get_num_threads(), 1)
            self.assertTrue(all(os.environ[k] == v for k, v in self.cpu._OFFLINE.items()))
            raise ValueError("interrupt")
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(threads, torch.get_num_threads())
        self.assertEqual(environment, {k: os.environ.get(k) for k in self.cpu._OFFLINE})


if __name__ == "__main__":
    unittest.main()

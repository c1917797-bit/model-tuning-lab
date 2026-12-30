"""CPU-only checks of the single-frontend gate before any framework import."""

from copy import deepcopy
import os
import unittest
from unittest.mock import Mock, patch

import switch_ascend_engine_cases as fx

runner = fx.runner


def _options(chunked=True, **updates):
    cfg = dict(fx.CFG, **updates)
    return runner.engine_args("model", cfg, chunked, cfg["tp"] * cfg["pp"] * cfg["dp"])


class SyncOptions(unittest.TestCase):
    def test_capacity_candidates_remain_expressible(self):
        opts = _options(dp=2, pp=2)
        original = deepcopy(opts)
        self.assertEqual(opts["data_parallel_size"], 2)
        self.assertEqual(runner.sync_issues(opts), ["dp_frontends_required"])
        self.assertEqual(original, opts)
        with patch.dict(os.environ, {"VLLM_DP_SIZE": "9"}):
            self.assertEqual(runner.sync_issues(_options(pp=2)), [])

    def test_scheduler_boundaries_match_effective_engine_args(self):
        # The threshold becomes zero when chunking is disabled.
        exact = dict(max_num_batched_tokens=1024, max_num_seqs=1024, max_model_len=1024)
        self.assertEqual(runner.sync_issues(_options(False, **exact, prefill_chunk=1025)), [])
        self.assertEqual(runner.sync_issues(_options(True, **exact, prefill_chunk=1024)), [])
        self.assertEqual(
            runner.sync_issues(_options(True, **exact, prefill_chunk=1025)),
            ["prefill_threshold_context"],
        )
        self.assertEqual(
            runner.sync_issues(_options(False, dp=2, max_num_seqs=1025)),
            ["dp_frontends_required", "unchunked_context_budget", "sequence_budget"],
        )


class SyncLaunch(unittest.TestCase):
    def setUp(self):
        self.fixture = fx.Process()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        env = patch.dict(os.environ, VLLM_DP_SIZE="1", VLLM_DP_RANK="0", VLLM_DP_RANK_LOCAL="0")
        env.start()
        self.addCleanup(env.stop)

    def rejected(self, options, reason):
        with (
            patch.dict(self.fixture.job, options=options),
            patch.object(runner.multiprocessing, "get_context", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, reason),
        ):
            self.fixture.launch()
        self.assertIsNone(self.fixture.instance.proc)

    def test_single_process_cannot_enter_distributed_rendezvous(self):
        self.rejected(_options(tp=1, dp=2), "dp_frontends_required")
        self.rejected(_options(False), "unchunked_context_budget")
        self.rejected(_options(max_num_seqs=1025), "sequence_budget")
        self.rejected(_options(prefill_chunk=4097), "prefill_threshold_context")

    def test_implicit_rank_overrides_are_rejected_before_spawn(self):
        for key, value in (
            ("VLLM_DP_SIZE", "2"),
            ("VLLM_DP_SIZE", "0"),
            ("VLLM_DP_SIZE", "bogus"),
            ("VLLM_DP_RANK", "1"),
            ("VLLM_DP_RANK_LOCAL", "1"),
        ):
            with self.subTest(key=key, value=value), patch.dict(os.environ, {key: value}):
                self.rejected(_options(), key)

    def test_inherited_settings_checked_again_before_child_import(self):
        for cfg, env in [(_options(), {"VLLM_DP_SIZE": "2"}), (_options(tp=1, dp=2), {})]:
            pipe = Mock()
            with (
                self.subTest(env=env),
                patch.dict(os.environ, env),
                patch.object(runner.os, "setsid", create=True),
                patch.object(runner, "audit_image", side_effect=AssertionError) as audit,
            ):
                runner._child(pipe, dict(self.fixture.job, options=cfg))
            audit.assert_not_called()
            pipe.send.assert_called_once_with((False, "ValueError"))
            pipe.close.assert_called_once_with()

    def test_constructor_cannot_introduce_a_late_dp_override(self):
        for field in ("environment", "argument", "scheduler"):
            pipe = Mock()

            def change(args, **kw):
                vars(args).update(kw)
                if field == "environment":
                    os.environ["VLLM_DP_SIZE"] = "2"
                elif field == "argument":
                    args.data_parallel_size = 2
                else:
                    args.long_prefill_token_threshold = args.max_model_len + 1

            with (
                self.subTest(field=field),
                patch.dict(os.environ, {}),
                patch.object(fx._Args, "__init__", change),
                patch.object(
                    fx._CpuEngine, "from_engine_args", side_effect=AssertionError
                ) as build,
            ):
                fx._cpu_child(pipe, self.fixture.job)
                build.assert_not_called()
                pipe.send.assert_called_once_with((False, "ValueError"))

    def test_explicit_single_frontend_still_runs_cpu_double(self):
        engine = self.fixture.launch()
        self.assertEqual(engine.ready["observed"]["settings"]["data_parallel_size"], 1)
        self.assertTrue(engine.close())

"""No framework imports. Cross-check live rank settings, scheduler and source identity."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import switch_ascend_engine_cases as engines
import switch_ascend_probe_cases as probes

launch = engines.runner
rank = launch.rank_probe


def schedule():
    raise AssertionError("inspection must not run a scheduler step")


def delay():
    return False


class Startup(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(probes.CFG, graph=1, mtp=0, kv_cache_gib=1.5)
        self.opts = launch.engine_args("model", self.cfg, True, 2)
        cfg = engines._config(self.opts)
        self.scheduler = NS(
            scheduler_config=deepcopy(cfg.scheduler_config),
            max_num_scheduled_tokens=128,
            max_num_running_reqs=2,
            max_model_len=256,
            has_mamba_layers=True,
            need_mamba_block_aligned_split=False,
            schedule=schedule,
        )
        self.core = NS(scheduler=self.scheduler, _should_throttle_prefills=delay)
        self.workers = [probes.Worker(i) for i in range(2)]
        for worker in self.workers:
            worker.vllm_config = deepcopy(cfg)
        self.change = lambda rows: rows

        def rpc(fn, *, args, timeout):
            with patch.object(rank, "identity", probes.where):
                return self.change([fn(w, *args) for w in self.workers])

        self.engine = NS(
            vllm_config=cfg,
            engine_core=NS(engine_core=self.core),
            collective_rpc=rpc,
            log_stats=False,
        )
        self.snapshot = launch.observed(self.engine, self.opts)
        pin = engines.sha256(Path(__file__).read_bytes()).hexdigest()
        self.image = dict(sources=dict(v1_core=pin, v1_scheduler=pin), worker_pins=probes.pins())

    def review(self):
        return launch._review_runtime(self.engine, self.image, self.snapshot)

    def test_graph_submode_kv_mamba_and_budget_must_match(self):
        original = self.review()
        self.assertEqual(len(original), 64)
        self.change = lambda rows: rows[::-1]
        self.assertEqual(original, self.review())
        self.assertEqual(self.snapshot["policy"]["kv_cache_memory_bytes"], 3 * (1 << 29))
        self.assertEqual(self.snapshot["policy"]["scheduled_tokens"], 128)
        v = self.workers[1].vllm_config
        for parent, key, wrong in (
            (v.compilation_config.cudagraph_mode, "name", "FULL_DECODE_ONLY"),
            (v.cache_config, "kv_cache_memory_bytes", 17),
            (v.cache_config, "kv_cache_memory_bytes", True),
            (v.cache_config, "mamba_cache_mode", "align"),
            (v.cache_config, "mamba_cache_mode", None),
            (v.scheduler_config, "max_num_scheduled_tokens", 64),
            (v.scheduler_config, "max_num_scheduled_tokens", False),
            (v.scheduler_config, "long_prefill_token_threshold", 32),
        ):
            with self.subTest(field=key, bad=wrong), patch.object(parent, key, wrong):
                with self.assertRaises(ValueError):
                    self.review()
        v.scheduler_config.max_num_scheduled_tokens = 128
        self.assertEqual(original, self.review())
        del v.scheduler_config.max_num_scheduled_tokens
        with self.assertRaises(ValueError):
            self.review()

    def test_missing_duplicate_rewritten_identity_or_rank_rejected(self):
        for change in (
            lambda rows: rows[1:],
            lambda rows: [rows[1], rows[1]],
            lambda rows: [rows[0], dict(rows[1], source=probes.pins() | {"runner": "0" * 64})],
            lambda rows: [rows[0], dict(rows[1], where=dict(rows[1]["where"], device=True))],
            lambda rows: [rows[0], dict(rows[1], where=dict(rows[1]["where"], lane=0))],
        ):
            self.change = change
            with self.assertRaisesRegex(ValueError, "worker policy"):
                self.review()

    def test_active_implementation_and_engine_fields(self):
        for key in ("v1_core", "v1_scheduler"):
            with patch.dict(self.image["sources"], {key: "f" * 64}):
                with self.assertRaisesRegex(ValueError, "unreviewed active"):
                    self.review()
        for parent, field, wrong in (
            (self.scheduler, "max_num_scheduled_tokens", 64),
            (self.scheduler.scheduler_config, "long_prefill_token_threshold", 32),
            (self.scheduler.scheduler_config, "enable_chunked_prefill", False),
            (self.scheduler, "max_num_running_reqs", 1),
            (self.scheduler, "max_model_len", 256 + 1),
            (self.scheduler, "need_mamba_block_aligned_split", True),
            (self.core, "_should_throttle_prefills", lambda: True),
        ):
            with self.subTest(field=field), patch.object(parent, field, wrong):
                with self.assertRaisesRegex(ValueError, "scheduler limits"):
                    self.review()

    def test_mode_threshold_matrix_and_invalid_quantities(self):
        for chunk, threshold in (
            (False, 64),
            (True, 0),
            (True, -1),
            (True, True),
            (1, 32),
            (False, False),
        ):
            options = dict(
                self.opts, enable_chunked_prefill=chunk, long_prefill_token_threshold=threshold
            )
            self.assertIn("prefill_threshold_mode", launch.sync_issues(options))
            with self.assertRaises(ValueError):
                launch._require_sync(options)
        for kwargs in (dict(graph=True), dict(kv_cache_gib=True), dict(kv_cache_gib=1e-12)):
            with self.assertRaises(ValueError):
                launch.engine_args("model", dict(self.cfg, **kwargs), True, 2)
            with self.assertRaises(ValueError):
                rank.expected_settings(dict(self.cfg, **kwargs))

    def test_drift_between_two_enabled_modes_invalidates_attached_probe_and_cleans_up(self):
        spec = probes.contract(dict(self.cfg, chunked_prefill=True))
        worker = self.workers[0]
        with (
            patch.object(rank, "identity", probes.where),
            patch.object(rank, "clock_domain", return_value=probes.CLOCK),
        ):
            rank.dispatch(worker, "attach", probes.SID, (spec, None))
            try:
                worker.vllm_config.compilation_config.cudagraph_mode.name = "PIECEWISE"
                with self.assertRaisesRegex(ValueError, "changed"):
                    rank.dispatch(worker, "state", probes.SID, ())
            finally:
                rank.dispatch(worker, "abort", probes.SID, ("fixture",))
        self.assertNotIn("execute_model", vars(worker))

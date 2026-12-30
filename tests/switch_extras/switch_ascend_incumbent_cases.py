"""Unpriced test-only bindings. Never reinterpret CPU fixtures as measurements."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_ascend_review_cases as inventory
import switch_large_search_cases as capacity

with patch.object(sys, "path", [inventory.SCRIPTS, *sys.path]):
    import switch_ascend_incumbent as inc

digest = inc.digest


def example(path, root, args):
    """Provide an identity-only plan without receipts for isolated caller tests."""
    old, ref = args["old"], args["case"]["checkpoints"]["source"]
    previous = dict(old, checkpoints=dict(target=ref))
    control = old["baseline"]
    other = dict(control, graph=1 - control["graph"])
    configs = {inc.NATIVE: control, inc.TREATMENT: other}
    profiles = dict(new=previous, configs=configs)
    manifests = dict(target=inventory.checkpoint.inventory(root / "old"))
    pre = dict(
        profiles=profiles, engine_inputs_checked=True, manifests=manifests, tokens={"new": {}}
    )
    image = args["image"], args["archive_sha256"]
    runtime = {
        inc.NATIVE: inc.review.host.identity(*image),
        inc.TREATMENT: inc.review.host.candidate_identity(
            *image, other, old.get("chunked_prefill", True)
        ),
    }
    arms = {
        name: dict(
            runtime_sha256=pin,
            hardware_sha256=args["hardware_sha256"],
            model_sha256=ref["weights_sha256"],
            tokenizer_sha256=ref["tokenizer_bundle_sha256"],
            devices=control["tp"] * control["dp"] * control["pp"],
        )
        for name, pin in runtime.items()
    }
    plan = dict(
        scope="offline_engine",
        preflight=pre,
        arms=arms,
        warmups=1,
        repeats=3,
        max_tokens=args["case"].get("max_tokens", 512),
    )
    path.write_bytes(json.dumps(dict(plan=plan, evidence={})).encode())
    return sha256(path.read_bytes()).hexdigest()


class Incumbent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class FixtureReview(inventory.Review):
            _class_cleanups = []

        cls.addClassCleanup(FixtureReview.doClassCleanups)
        FixtureReview.setUpClass()
        cls.source = FixtureReview

    def setUp(self):
        args = self.source.base
        self.opts = {
            k: deepcopy(args[k])
            for k in ("case", "old", "image", "archive_sha256", "hardware_sha256")
        }
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "incumbent"
        self.opts["expected_sha256"] = example(self.path, self.source.root, self.opts)

    def test_hash_without_replay_cannot_choose_an_incumbent(self):
        with self.assertRaisesRegex(ValueError, "incomplete incumbent"):
            inc.select(self.path, **self.opts)
        self.path.write_bytes(b'{"model":"unrelated","measurements":[]}')
        self.opts["expected_sha256"] = sha256(self.path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "original incumbent"):
            inc.verify_incumbent(self.path, **self.opts)

    def test_same_context_and_selected_settings_required(self):
        old = deepcopy(self.opts["old"])
        with patch.object(inc, "_replay", return_value=(inc.TREATMENT, {})):
            chosen = inc.select(self.path, **self.opts)
            self.assertEqual(self.opts["old"], old)
            self.assertNotEqual(chosen["old"]["baseline"], old["baseline"])
            self.assertFalse(chosen["device_requested"] or chosen["quality_evidence"])
            with self.assertRaisesRegex(ValueError, "configuration"):
                inc.verify_incumbent(self.path, **self.opts)
            self.opts["old"] = chosen["old"]
            self.assertEqual(
                inc.verify_incumbent(self.path, **self.opts), self.opts["expected_sha256"]
            )
            self.opts["old"]["chunked_prefill"] = not chosen["old"]["chunked_prefill"]
            with self.assertRaisesRegex(ValueError, "configuration"):
                inc.verify_incumbent(self.path, **self.opts)

    def test_repinning_cannot_bridge_different_contexts(self):
        prior = json.loads(self.path.read_bytes())["plan"]
        for key in (
            "runtime_sha256",
            "hardware_sha256",
            "model_sha256",
            "tokenizer_sha256",
            "stop_contract",
        ):
            for name in (inc.NATIVE, inc.TREATMENT):
                plan = deepcopy(prior)
                plan["arms"][name][key] = digest("drift")
                with self.assertRaisesRegex(ValueError, "runtime, hardware"):
                    inc._bind(
                        plan, **{k: v for k, v in self.opts.items() if k != "expected_sha256"}
                    )
        for override in (dict(warmups=2), dict(max_tokens=1024), dict(scope="fixture")):
            with self.assertRaisesRegex(ValueError, "scope or protocol"):
                inc._bind(
                    dict(prior, **override),
                    **{k: v for k, v in self.opts.items() if k != "expected_sha256"},
                )

    def test_unused_scheduler_label_cannot_define_a_different_runtime(self):
        plan = json.loads(self.path.read_bytes())["plan"]
        cfg = self.opts["old"]["baseline"].copy()
        cfg["concurrency"] += 1
        plan["preflight"]["profiles"]["configs"][inc.TREATMENT] = cfg
        plan["arms"][inc.TREATMENT]["runtime_sha256"] = inc.review.host.candidate_identity(
            self.opts["image"],
            self.opts["archive_sha256"],
            cfg,
            self.opts["old"].get("chunked_prefill", True),
        )
        with self.assertRaisesRegex(ValueError, "same effective incumbent"):
            inc._bind(plan, **{k: v for k, v in self.opts.items() if k != "expected_sha256"})

    def test_large_winner_respects_dispatch_switches_and_current_limits(self):
        old = json.loads(inc.search.TEMPLATE.read_bytes())
        cfg = dict(old["baseline"], max_num_batched_tokens=16000)
        tok = capacity.tokens(old["model"]["config_sha256"])
        arms = {
            name: dict(
                model_sha256=digest(role),
                tokenizer_sha256=tok["tokenizer_bundle_sha256"],
                runtime_sha256=digest(name),
                hardware_sha256=digest("hardware"),
                devices=4,
            )
            for name, role in inc.prep.ROLES.items()
        }
        plan = inc.history.workload.plan(arms, scope="fixture")
        plan["preflight"] = dict(
            tokens={"new": tok},
            manifests=dict(target=dict(tokenizer_bundle_sha256=tok["tokenizer_bundle_sha256"])),
        )
        inc._check_old(plan, old, cfg, True)
        for key in inc.search.DISABLED:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "unsupported incumbent"):
                inc._check_old(plan, old, dict(cfg, **{key: 1}), True)
            with self.assertRaisesRegex(ValueError, "unsupported incumbent"):
                inc._check_old(plan, dict(old, space=dict(old["space"], **{key: [1]})), cfg, True)
        with self.assertRaisesRegex(ValueError, "generation cap"):
            inc._check_old(plan, dict(old, max_tokens=1024), cfg, True)
        with self.assertRaisesRegex(ValueError, "first_prefill_budget"):
            inc._check_old(plan, old, dict(cfg, max_num_batched_tokens=15999), True)
        constrained = dict(old, limits=dict(old["limits"], allow_tp=False))
        with self.assertRaisesRegex(ValueError, "fixed_tp"):
            inc._check_old(plan, constrained, dict(cfg, tp=2, dp=2), True)

    def test_one_winner_across_widths_and_no_metric_tradeoffs(self):
        def arm(ns):
            return dict(
                runs=[dict(requests=320, measured_ns=ns)] * 3,
                median=dict.fromkeys(inc.history.metrics._METRICS, 1),
            )

        def row(n):
            return dict(
                batch=n,
                same_tokenizer=True,
                reasons=[],
                arms={inc.NATIVE: arm(100), inc.TREATMENT: arm(101)},
                pooled={k: dict(throughput_margin=-0.01) for k in inc.history.metrics._RATES},
                pooled_latency={k: dict(latency_margin=0) for k in inc.history.metrics._LATENCIES},
            )

        rows = [row(n) for n in (1, 5, 8, 16)]
        self.assertEqual(inc._winner(rows), inc.NATIVE)
        bad = rows[-1]
        bad["arms"][inc.TREATMENT] = arm(100)
        with self.assertRaisesRegex(ValueError, "tie"):
            inc._winner(rows)
        bad["arms"][inc.TREATMENT] = arm(99)
        with self.assertRaisesRegex(ValueError, "differs"):
            inc._winner(rows)
        rows[-1] = row(16)
        rows[-1]["pooled_latency"]["ttft_p95_ms"]["latency_margin"] = 0.0001
        with self.assertRaisesRegex(ValueError, "trade-off"):
            inc._winner(rows)
        rows[-1]["reasons"] = ["new_native.unstable.tokens_per_s"]
        with self.assertRaisesRegex(ValueError, "unstable"):
            inc._winner(rows)

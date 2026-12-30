"""Small metadata and synthetic length fixtures. No checkpoint, device or service."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_large_layout_cases as fixtures

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_arch
    import switch_large_layout as layout
    import switch_large_rank as ranking
    import switch_large_search as planner
    import switch_rewrite_dataset as dataset
    from switch_trial import digest


def tokens(config):
    """Keep actual row identities, but construct a stress case for the padded tail."""
    data = dataset._workload(dataset.corpus())["prompts"]
    values = list(data.values())
    heavy = set(values[:11] + values[-5:])
    return dict(
        schema="switch-rewrite-tokenizer/v1",
        config_sha256=config,
        max_position_embeddings=262144,
        vocab_size=248320,
        tokenizer_bundle_sha256=digest("fixture"),
        tokenizer_json_sha256=digest("vocab"),
        request_order_sha256=digest(list(data)),
        requests={
            k: dict(
                input_tokens=1000 if prompt in heavy else 1,
                prompt_sha256=prompt,
                input_ids_sha256=digest([prompt]),
            )
            for k, prompt in data.items()
        },
    )


class LargeSearch(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        cfg = self.root / "config.json"
        cfg.write_text(json.dumps(fixtures.fixture()))
        self.arch = switch_arch.inspect_config(cfg)
        self.layout = layout.inspect(self.root)
        self.case = json.loads(planner.TEMPLATE.read_bytes())

    def bounded(self, **axes):
        baseline = self.case["baseline"]
        baseline["max_num_batched_tokens"] = 16384
        self.case["max_candidates"] = 1
        self.case["space"] = {k: [v] for k, v in baseline.items()}
        self.case["space"].update(axes)
        return planner.search(self.case, self.arch, self.layout, tokens=tokens(self.arch["sha256"]))

    def test_four_device_arm_survives_single_slot_cap(self):
        result = self.bounded(tp=[4, 2], dp=[1, 2])
        self.assertEqual(result["evaluated"], 3)
        self.assertEqual(result["rejected"], {"devices": 1, "arm_devices": 1})
        self.assertEqual(result["outside_shortlist"], 0)
        self.assertEqual(result["candidates"], [dict(self.case["baseline"], tp=2, dp=2)])
        self.assertEqual(result["estimates"][0]["devices"], 4)

    def test_priced_design_matches_fixed_design_under_one_trial_limit(self):
        self.case["max_trials"] = 1
        result = self.bounded(graph=[0, 1], prefill_chunk=[1024, 512, 2048])
        selected = dict(self.case["baseline"], prefill_chunk=512)
        self.assertEqual(result["candidates"], [selected])
        # Without a reviewed book, graph mode still has its ordinary first trial.
        self.assertEqual(ranking._space(self.case, None)["candidates"][0]["graph"], 1)
        # A quote key alone must not make an ordinary rewrite into a dispatch.
        unbound = dict(quotes={digest(selected): {}})
        general = dict(self.case, rewrite_reserves_sha256=digest(unbound))
        self.assertEqual(
            ranking._space(general, unbound), planner.switch_space.enumerate_space(general)
        )
        book = dict(quotes=unbound["quotes"])
        target = dict(architecture="qwen3_5", config_sha256=self.case["model"]["config_sha256"])
        profile = dict(
            self.case,
            price={},
            model=dict(self.case["model"], layer_types=planner.TEXT["layer_types"]),
            checkpoints=dict(target=dict(manifest_sha256=digest(target))),
        )
        plan = dict(
            scope="offline_engine",
            arms=dict(new_optimized={}),
            preflight=dict(
                engine_inputs_checked=True,
                manifests=dict(target=target),
                profiles=dict(new=profile),
            ),
        )
        book["entries"] = [dict(plan=plan)]
        case = dict(profile, rewrite_reserves_sha256=digest(book))
        original = deepcopy(case)
        rebuilt = ranking._space(case, book)
        self.assertEqual(rebuilt["candidates"], [selected])
        self.assertEqual(rebuilt["evaluated"], 1)
        self.assertTrue(rebuilt["truncated"])
        self.assertEqual(rebuilt["estimates"], [planner.switch_space.estimate(case, selected)])
        self.assertEqual(case, original)
        with self.assertRaisesRegex(ValueError, "reservation"):
            ranking._space(case, dict(quotes={}))
        for cfg in (
            self.case["baseline"],
            dict(selected, graph=1),
            dict(selected, prefill_chunk=2048),
            dict(selected, prefill_chunk=256),
        ):
            changed = dict(book, quotes={digest(cfg): {}})
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError, "bounded screening"):
                ranking._space(dict(case, rewrite_reserves_sha256=digest(changed)), changed)
        for keys in ([], [digest(selected)] * 2, [digest(selected), digest("extra")]):
            with self.assertRaisesRegex(ValueError, "shortlist size"):
                planner.reviewed_space(case, keys)
        # Execution and diagnostic pins are added after prepricing.
        funded = dict(
            case,
            screen_allocation_sha256=digest("header"),
            rewrite_profile_sha256=digest("profile"),
        )
        self.assertEqual(ranking._space(funded, book), rebuilt)
        for variant in (
            dict(plan, scope="fixture"),
            dict(plan, arms=dict(new_optimized=dict(operator_sha256=digest("op")))),
            dict(plan, preflight=dict(plan["preflight"], engine_inputs_checked=False)),
            dict(
                plan,
                preflight=dict(plan["preflight"], manifests=dict(target=dict(target, other=True))),
            ),
            dict(plan, preflight=dict(plan["preflight"], profiles=dict(new=self.case))),
        ):
            other = dict(book, entries=[dict(plan=variant)])
            candidate = dict(case, rewrite_reserves_sha256=digest(other))
            self.assertEqual(
                ranking._space(candidate, other), planner.switch_space.enumerate_space(candidate)
            )

    def test_screening_lengths_and_device_count_rechecked_even_with_matching_key(self):
        self.bounded(tp=[4, 2], dp=[1, 2], max_model_len=[9216, 4096])
        for cfg in (
            dict(self.case["baseline"], tp=2),
            dict(self.case["baseline"], max_model_len=4096),
        ):
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError, "bounded screening"):
                planner.reviewed_space(self.case, [digest(cfg)])

    def test_corrected_weights_switches_and_no_template_mutation(self):
        original = deepcopy(self.case)
        result = planner.search(self.case, self.arch, self.layout)
        self.assertEqual(self.case, original)
        self.assertEqual(result["status"], "capacity_only")
        self.assertNotIn("fixed_batches", result)
        self.assertEqual(result["parameter_count"], 27_781_427_952)
        self.assertGreater(result["weight_bytes"], fixtures.BF16_BYTES)
        baseline = result["baseline_estimate"]
        self.assertGreater(baseline["vision_weights_gib"], 0.9)
        self.assertGreater(baseline["weights_gib"], 15.6)
        self.assertTrue(result["candidates"])
        self.assertTrue(all(not row[k] for row in result["candidates"] for k in planner.DISABLED))
        self.assertEqual(
            result["evaluated"],
            len(result["candidates"])
            + sum(result["rejected"].values())
            + result["outside_shortlist"],
        )
        self.assertFalse(result["device_requested"] or result["deployment_permitted"])
        self.assertFalse(result["timing_measured"] or result["service_evidence"])

    def test_supplemental_padding_and_one_token_boundary(self):
        self.case["space"] = {k: [v] for k, v in self.case["baseline"].items()}
        self.case["space"]["max_num_batched_tokens"] = [15999, 16000]
        data = tokens(self.arch["sha256"])
        result = planner.search(self.case, self.arch, self.layout, tokens=data)
        self.assertEqual(result["fixed_batches"]["widths"], [1, 5, 8, 16])
        self.assertEqual(result["fixed_batches"]["rows"], 357)
        self.assertEqual(result["fixed_batches"]["padding"], [0, 3, 3, 11])
        self.assertFalse(result["baseline_estimate"]["feasible"])
        self.assertEqual(result["rejected"], {"fixed_token_budget": 1})
        self.assertEqual([x["max_num_batched_tokens"] for x in result["candidates"]], [16000])
        peaks = result["estimates"][0]["peak_tokens"]["16"]
        self.assertLess(peaks["batches"], 15999)
        self.assertEqual(peaks["coverage"], 16000)
        self.assertNotIn("prompt_sha256", json.dumps(result))

    def test_different_input_positions_and_aliases_are_not_accepted(self):
        for error in ("coverage", "alias", "order", "config"):
            data = tokens(self.arch["sha256"])
            rows = data["requests"]
            a, b = list(rows.values())[:2]
            if error == "coverage":
                rows.popitem()
            elif error == "alias":
                b["input_ids_sha256"] = a["input_ids_sha256"]
            else:
                data["config_sha256" if error == "config" else "request_order_sha256"] = digest(3)
            with self.subTest(error=error), self.assertRaises(ValueError):
                planner.search(None, self.arch, self.layout, tokens=data)

    def test_unreviewed_layout_or_unsafe_baseline_cannot_be_searched(self):
        for status in ("unsupported", "index_mismatch"):
            result = planner.search(None, self.arch, dict(self.layout, status=status))
            self.assertFalse(result["candidates"])
        self.case["baseline"]["graph"] = 1
        self.assertEqual(planner.search(self.case, self.arch, self.layout)["status"], "unsupported")
        self.case["baseline"]["graph"] = 0
        self.case["hardware"]["hbm_gib"] = 10
        result = planner.search(self.case, self.arch, self.layout)
        self.assertEqual(result["status"], "infeasible_baseline")
        self.assertEqual(result["baseline_estimate"]["reason"], "hbm")

    def test_larger_inventory_increases_estimate_and_binds_tokenizer(self):
        manifest = dict(
            schema="switch-checkpoint/v1",
            architecture="qwen3_5",
            config_sha256=self.arch["sha256"],
            dtype="BF16",
            max_position_embeddings=262144,
            vocab_size=248320,
            weights_sha256=digest("weights"),
            tokenizer_bundle_sha256=digest("different"),
            weight_index_sha256=digest("index"),
            parameter_count=28_000_000_000,
            total_bytes=56_000_000_000,
        )
        result = planner.search(None, self.arch, self.layout, manifest)
        self.assertEqual(result["weight_bytes"], manifest["total_bytes"])
        with self.assertRaisesRegex(ValueError, "tokenization"):
            planner.search(None, self.arch, self.layout, manifest, tokens(self.arch["sha256"]))

    @unittest.skipUnless(importlib.util.find_spec("tokenizers"), "local tokenizer dependency")
    def test_real_encoding_of_all_rows_using_a_fixture_vocabulary_only(self):
        import switch_rewrite_tokenizer_cases as tokenizer

        tokenizer.make_bundle(self.root)
        cfg = self.root / "config.json"
        cfg.write_text(json.dumps(fixtures.fixture()))
        encoded = tokenizer.preflight.inspect(self.root, dataset.corpus())
        result = planner.search(None, self.arch, self.layout, tokens=encoded)
        maximum = max(r["input_tokens"] for r in encoded["requests"].values())
        self.assertEqual(result["fixed_batches"]["max_input_tokens"], maximum)
        self.assertEqual(result["fixed_batches"]["tokens_sha256"], digest(encoded))
        self.assertEqual(result["fixed_batches"]["max_tokens"], 512)
        self.assertFalse(result["timing_measured"])

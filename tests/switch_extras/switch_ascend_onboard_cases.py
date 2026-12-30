"""Audit small fixture manifests and the genuine 357-row grouping. No service access."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_large_layout_cases as fixtures
from switch_large_search_cases import tokens

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_ascend_handoff as handoff
    import switch_ascend_onboard as ob
    from switch_trial import digest


class Onboard(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = json.loads(ob.pair.search.TEMPLATE.read_bytes())
        base.update(
            chunked_prefill=True,
            workloads=[
                dict(batch=n, input_tokens=128, output_tokens=16, weight=1)
                for n in ob.pair.dataset.WIDTHS
            ],
        )
        self.policy = dict(models={}, framework="isolated-test", **{k: base[k] for k in ob._FIELDS})
        self.policy["baseline"]["max_num_batched_tokens"] = 16384
        self.policy["max_trials"] = 48
        self.catalog = json.loads(ob.pair.CATALOG.read_bytes())
        self.roots = {}
        self.infos = {}
        self.listings = {}
        self.tokens = {}
        for i, (role, s) in enumerate(ob.pair.prep.SIDES.items()):
            root = self.roots[s] = Path(tmp.name) / s
            root.mkdir()
            cfg = json.dumps(fixtures.fixture(), indent=i).encode()
            (root / "config.json").write_bytes(cfg)
            config = self.catalog[s + "_sha256"] = sha256(cfg).hexdigest()
            index = fixtures.Layout.index(type("Index", (), {"cfg": root / "config.json"})())
            idx = json.dumps(index).encode()
            (root / "model.safetensors.index.json").write_bytes(idx)
            pin = sha256(idx).hexdigest()
            shards = {k: digest([s, k]) for k in sorted(set(index["weight_map"].values()))}
            meta = {k: digest([k, s]) for k in ("tokenizer.json", "tokenizer_config.json")}
            self.infos[root] = dict(
                schema="switch-checkpoint/v1",
                architecture="qwen3_5",
                config_sha256=config,
                index_sha256=pin,
                weight_index_sha256=pin,
                weights_sha256=digest(s),
                tokenizer_bundle_sha256=digest("fixture"),
                tokenizer_files=meta,
                shards=len(shards),
                shards_sha256=digest(sorted(shards.items())),
                parameter_count=fixtures.BF16_BYTES // 2,
                total_bytes=fixtures.BF16_BYTES,
                max_position_embeddings=262144,
                vocab_size=248320,
                dtype="BF16",
                auxiliary={"vision": dict(status="shape_match", tensors=1)},
                unverified_layout_tensors=0,
            )
            self.tokens[role] = tokens(config)
            rev = ("a" if s == "source" else "b") * 40
            files = {**shards, **meta, "config.json": config, "model.safetensors.index.json": pin}
            rows = [
                dict(Name=k, Path=k, Revision=rev, Type="blob", Size=10, Sha256=v)
                for k, v in files.items()
            ]
            data = self.listings[s] = json.dumps(
                dict(Code=200, Success=True, Data=dict(Files=rows))
            ).encode()
            self.policy["models"][s] = dict(
                name=s, revision=rev, listing_sha256=sha256(data).hexdigest()
            )
        self.start(ob.checkpoint, "_read", return_value=({}, {}))
        self.inventory = self.start(ob.checkpoint, "inventory", side_effect=self.infos.__getitem__)
        self.start(ob.pair, "_encode", return_value=(dict(status="encoded"), self.tokens))
        self.start(ob.state, "_input", return_value=([1, 2], 248320))
        self.engine = self.start(ob.refs.host.launch, "Engine")

    def start(self, target, name, **kw):
        stub = patch.object(target, name, **kw)
        self.addCleanup(stub.stop)
        return stub.start()

    def run_pair(self, **changes):
        return ob.prepare(
            **self.roots,
            policy=self.policy,
            listings=self.listings,
            catalog=self.catalog,
            **changes,
        )

    def replica_space(self):
        self.policy["framework"] = "vllm=0.30.0|vllm_ascend=0.30.0|cann=9.2.1"
        self.policy["space"] = {k: [v] for k, v in self.policy["baseline"].items()}
        self.policy["space"].update(tp=[4, 2], dp=[1, 2])

    def test_replica_only_draft_is_unpriced_and_handoff_requires_explicit_opt_in(self):
        self.replica_space()
        original = deepcopy(self.policy)
        draft = self.run_pair()
        self.assertEqual(self.policy, original)
        self.assertEqual(draft["action"], "review_inputs")
        self.assertIn("target_replica_review", draft["pending"])
        self.assertEqual(draft["treatments"], [])
        self.assertIsNone(draft["target_control"]["selected"])
        self.assertNotIn("target_replicas", draft["case"])
        self.assertNotIn("price", draft["case"])
        self.assertFalse(draft["reviewed"] or draft["catalog"]["reviewed"])
        preview = draft["target_replica_preview"]
        self.assertEqual(preview["status"], "review_required")
        self.assertFalse(preview["reviewed"] or preview["prepriced"] or preview["device_requested"])
        self.assertEqual([r["config"]["dp"] for r in preview["candidates"]], [2])
        self.assertTrue(preview["requires_opt_in"])
        manifests = {side: self.infos[root] for side, root in self.roots.items()}
        # A preview never authorizes or replaces the independently rebuilt screen.
        original_preview = deepcopy(preview)
        preview["candidates"][0]["config"]["dp"] = 9
        screens = handoff.bundle_api._screen(self.roots, draft, manifests, target_replicas=True)
        packet = dict(case=draft["case"])
        self.assertEqual(handoff._shortlist(packet, screens, False), [])
        self.assertNotIn("target_replicas", packet["case"])
        ordered = handoff._shortlist(packet, screens, True)
        self.assertEqual(ordered, original_preview["candidates"])
        self.assertTrue(packet["case"]["target_replicas"])
        self.assertNotIn("target_replicas", draft["case"])
        for key in ("screen_sha256", "candidates", "deferred"):
            self.assertEqual(packet["replica_choices"][key], original_preview[key])
        self.engine.assert_not_called()

    def test_ordinary_treatments_stay_separate_from_optional_replica_preview(self):
        self.replica_space()
        self.policy["space"]["prefill_chunk"] = [1024, 512]
        draft = self.run_pair()
        self.assertEqual(draft["action"], "review_inputs")
        self.assertEqual([c["dp"] for c in draft["treatments"]], [1])
        self.assertNotIn("target_replica_review", draft["pending"])
        preview = draft["target_replica_preview"]
        self.assertEqual(preview["status"], "review_required")
        self.assertIn("external_dp_requires_independent_review", preview["reasons"])
        self.assertTrue(preview["candidates"])
        self.assertTrue(all(c["config"]["dp"] > 1 for c in preview["candidates"]))
        self.assertNotIn("target_replicas", draft["case"])
        self.engine.assert_not_called()

    def test_unsupported_or_rejected_replica_does_not_unlock_an_empty_space(self):
        self.replica_space()
        self.policy["framework"] = "isolated-test"
        draft = self.run_pair()
        self.assertEqual(draft["action"], "revise_search_space")
        self.assertNotIn("case", draft)
        self.assertEqual(draft["target_replica_preview"]["status"], "unsupported")
        self.assertTrue(draft["target_replica_preview"]["reasons"])
        self.replica_space()
        with patch.object(
            ob.refs.host.replica_screen, "preflight", side_effect=ValueError("blocked")
        ):
            blocked = self.run_pair()
        self.assertEqual(blocked["action"], "revise_search_space")
        self.assertNotIn("case", blocked)
        preview = blocked["target_replica_preview"]
        self.assertFalse(preview["candidates"])
        self.assertIn(["blocked"], [row["reasons"] for row in preview["deferred"]])
        self.policy["limits"]["dp1_only"] = True
        denied = self.run_pair()
        self.assertEqual(denied["action"], "revise_search_space")
        self.assertNotIn("case", denied)
        preview = denied["target_replica_preview"]
        self.assertEqual(preview["status"], "no_candidate")
        self.assertTrue(preview["capacity_rejections"]["plugin_topology"])
        self.engine.assert_not_called()

    def test_scans_once_and_binds_both_real_metadata_sides(self):
        snapshot = deepcopy(self.policy)
        result = self.run_pair()
        self.assertEqual(self.policy, snapshot)
        self.assertEqual(self.inventory.call_count, 2)
        self.engine.assert_not_called()
        self.assertEqual(result["action"], "review_inputs")
        self.assertEqual(result["case_sha256"], digest(result["case"]))
        self.assertEqual(
            result["catalog"]["checkpoints_sha256"], digest(result["case"]["checkpoints"])
        )
        self.assertFalse(result["catalog"]["reviewed"])
        self.assertFalse(result["device_requested"] or result["old_best_verified"])
        self.assertIn("independent_layout_references", result["pending"])
        self.assertIn("screen_source", result["pending"])
        self.assertIn("vision", result["layout_gaps"]["source"])
        self.assertEqual(result["case"]["state_probe"]["prompt_tokens"], 2)
        for side, profile, role in (("source", "old", "old"), ("target", "case", "new")):
            model = result[profile]["model"]
            self.assertEqual(model["name"], side)
            self.assertEqual(model["config_sha256"], self.catalog[side + "_sha256"])
            self.assertEqual(model["revision"], snapshot["models"][side]["revision"])
            self.assertEqual(result["capacity"][role]["fixed_batches"]["rows"], 357)

    def test_changed_tokenizer_cannot_supply_a_draft(self):
        self.infos[self.roots["source"]]["tokenizer_files"]["tokenizer_config.json"] = digest(
            "different template"
        )
        result = self.run_pair()
        self.assertEqual(result["action"], "review_origin")
        self.assertEqual(result["origins"]["source"]["changed"], ["tokenizer_config.json"])
        self.assertNotIn("case", result)

    def test_no_reread_for_bad_listing_or_alias(self):
        with self.assertRaises(ValueError):
            ob.prepare(
                self.roots["source"],
                self.roots["source"],
                policy=self.policy,
                listings=self.listings,
            )
        self.listings["target"] += b" "
        with self.assertRaises(ValueError):
            self.run_pair()
        self.inventory.assert_not_called()

    def test_short_budget_and_wrong_catalog(self):
        self.policy["baseline"]["max_num_batched_tokens"] = 15999
        self.policy["space"]["max_num_batched_tokens"] = [4096, 15999]
        result = self.run_pair()
        self.assertEqual(result["action"], "revise_baseline")
        self.assertEqual(
            result["capacity"]["new"]["baseline_estimate"]["reason"], "fixed_token_budget"
        )
        self.assertNotIn("case", result)
        self.catalog["target_sha256"] = self.catalog["source_sha256"]
        with self.assertRaises(ValueError):
            self.run_pair()

    def test_repairs_only_fixed_token_limit_inside_domain_and_rescreens_both(self):
        self.policy["baseline"]["max_num_batched_tokens"] = 8064
        self.policy["space"]["max_num_batched_tokens"] = [20000, 16384, 8064]
        original = deepcopy(self.policy)
        result = self.run_pair()
        self.assertEqual(self.policy, original)
        self.assertEqual(result["baseline_revision"]["required"], 16000)
        self.assertIn("baseline_revision", result["pending"])
        self.assertEqual(self.inventory.call_count, 2)
        for role, profile in (("old", "old"), ("new", "case")):
            self.assertEqual(result[profile]["baseline"]["max_num_batched_tokens"], 16384)
            self.assertTrue(result["capacity"][role]["baseline_estimate"]["feasible"])
        self.policy["hardware"]["hbm_gib"] = 10
        failed = self.run_pair()
        self.assertEqual(failed["action"], "revise_baseline")
        self.assertNotIn("baseline_revision", failed)

    def test_screen_group_or_scheduler_alone_can_raise_the_common_budget(self):
        for tokenized in self.tokens.values():
            for row in tokenized["requests"].values():
                row["input_tokens"] = 128
        self.policy["baseline"]["max_num_batched_tokens"] = 4096
        self.policy["space"]["max_num_batched_tokens"] = [4096, 8192, 16384]
        self.policy["workloads"][-1]["input_tokens"] = 1024
        draft = self.run_pair()
        self.assertEqual(draft["action"], "review_inputs")
        revision = draft["baseline_revision"]
        self.assertEqual(revision["reason"], "screening_token_budget")
        self.assertEqual(revision["screening"]["16"], 16384)
        self.assertEqual(revision["limits"]["fixed"], 2048)
        self.assertEqual(revision["proposed"], 16384)
        self.assertEqual(self.policy["baseline"]["max_num_batched_tokens"], 4096)
        for side in ("case", "old"):
            self.assertEqual(draft[side]["baseline"]["max_num_batched_tokens"], 16384)
        self.policy["workloads"][-1]["input_tokens"] = 128
        self.policy["chunked_prefill"] = False
        draft = self.run_pair()
        self.assertEqual(draft["baseline_revision"]["reason"], "scheduler_token_budget")
        self.assertEqual(draft["baseline_revision"]["required"], 9216)
        self.assertEqual(draft["baseline_revision"]["proposed"], 16384)
        self.policy["space"]["max_num_batched_tokens"] = [4096, 8192]
        denied = self.run_pair()
        self.assertNotIn("baseline_revision", denied)
        self.assertNotIn("case", denied)
        self.engine.assert_not_called()

    def test_first_tick_below_chunk_still_accounts_for_all_fixed_groups(self):
        self.policy["baseline"]["max_num_batched_tokens"] = 512
        self.policy["space"]["max_num_batched_tokens"] = [512, 1024, 16384]
        draft = self.run_pair()
        self.assertEqual(draft["baseline_revision"]["required"], 16000)
        self.assertEqual(draft["baseline_revision"]["proposed"], 16384)
        self.assertTrue(all(c["baseline_estimate"]["feasible"] for c in draft["capacity"].values()))

    def test_changed_directory_and_screen_cannot_pass(self):
        with (
            patch.object(ob, "_snapshot", side_effect=[1, 2]),
            self.assertRaisesRegex(ValueError, "changed during"),
        ):
            self.run_pair()
        with (
            patch.object(ob.screen, "build", return_value={"case_sha256": digest("old case")}),
            self.assertRaisesRegex(ValueError, "screening cohort"),
        ):
            self.run_pair(paths={})

    def test_fixed_batch_fit_does_not_authorize_oversized_screening(self):
        self.policy["workloads"][-1]["output_tokens"] = self.policy["baseline"]["max_model_len"]
        result = self.run_pair()
        self.assertEqual(result["action"], "revise_screening")
        self.assertNotIn("case", result)

    def test_batch_and_concurrency_labels_are_not_an_engine_optimization(self):
        plan = dict(self.policy, model=dict(name="model"))
        control = plan["baseline"]
        alias = dict(control, concurrency=control["concurrency"] + 1)
        cheaper = dict(control, prefill_chunk=512)
        configs = [control, alias, dict(control, batch=64), cheaper, dict(cheaper, concurrency=64)]
        self.assertEqual(list(ob._treatments(plan, configs)), [cheaper])
        plan["chunked_prefill"] = False
        self.assertEqual(list(ob._treatments(plan, configs)), [])

    def test_offline_exact_cover_with_and_without_scipy(self):
        options = {"all": (["x", "y"], 0.3), "x": (["x"], 0.1), "y": (["y"], 0.1)}
        tiers = {"all": 4, "x": 1, "y": 0}
        for fee, selected in ((0.1, ["x", "y"]), (None, ["all"]), (0.1000000001, ["all"])):
            data = dict(
                nodes=["x", "y"],
                options=options,
                interactions=[["x", "y", fee]],
                intervention=tiers,
            )
            expected = ob.switch_planner.cover(**data)
            with self.subTest(fee=fee), patch.dict(sys.modules, {"scipy.optimize": None}):
                actual = ob.switch_planner.cover(**data)
                self.assertEqual(expected, actual)
                self.assertEqual(actual["selected"], selected)
        with patch.dict(sys.modules, {"scipy.optimize": None}):
            with self.assertRaisesRegex(ValueError, "no verified feasible cover"):
                ob.switch_planner.cover(["x", "y"], {"x": options["x"]}, [])
            with self.assertRaisesRegex(ValueError, "large exact cover"):
                ob.switch_planner.cover(["x"], {str(i): (["x"], i) for i in range(65)}, [])

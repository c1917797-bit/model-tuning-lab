"""Private toy checkpoints and local image inventory. No runtime, quote or service."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from switch_ascend_engine_cases import _fixture, inv
from switch_rewrite_preflight_cases import prepare_test, sample_plan

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_ascend_review as review
    import switch_checkpoint as checkpoint
    import switch_concurrent_plan as service
    import switch_concurrent_source as sources
    import switch_rewrite_concurrent as online
    from switch_trial import digest


class Plan(unittest.TestCase):
    def setUp(self):
        prefix = patch.object(
            sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]
        )
        prefix.start()
        self.addCleanup(prefix.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        _, profiles = prepare_test(base)
        self.roots = {"source": base / "old", "target": base / "new"}
        self.manifests = {}
        pins = {}
        for role, side in (("old", "source"), ("new", "target")):
            root = self.roots[side]
            ids = [257, 258] if role == "old" else 257
            (root / "generation_config.json").write_text(json.dumps(dict(eos_token_id=ids)))
            info = self.manifests[side] = checkpoint.inventory(root)
            profile = profiles[role]
            profile.pop("synthetic")
            profile["model"]["framework"] = "vllm=0.30.0|vllm_ascend=0.30.0|cann=9.2.1"
            pins[side] = checkpoint.pin(info, profile["model"]["name"], "test")
        release = "0.30.0"
        _fixture(base / "image", release)
        image = inv.inspect_image(base / "image")
        registry = base / "registry.json"
        registry.write_text(json.dumps({release: image}))
        swap = patch.object(review.launch, "REGISTRY", registry)
        swap.start()
        self.addCleanup(swap.stop)
        case = dict(profiles["new"], checkpoints=pins)
        self.args = dict(
            **self.roots,
            case=case,
            old=profiles["old"],
            candidates=[dict(case["baseline"], max_model_len=n) for n in (8192, 12288)],
            image=image,
            frontend=dict(
                schema="switch-completion-source/v1",
                version=release,
                sources=deepcopy(sources.SOURCES[release]),
            ),
            session_s=120,
            cleanup_s=10,
            timeout_s=30,
        )

    def build(self, **kw):
        return service.prepare(**dict(self.args, **kw))

    def test_exact_native_source_and_candidate_bindings_without_mutating_the_inputs(self):
        case = deepcopy(self.args["case"])
        ready = self.build()
        self.assertEqual(self.args["case"], case)
        self.assertEqual(ready, self.build(case=ready, manifests=self.manifests))
        self.assertEqual(ready.keys() - case.keys(), {"concurrent_validation"})
        spec = ready["concurrent_validation"]
        self.assertEqual(spec["supervisor"], "builtin")
        self.assertEqual(spec["stop_ids"], dict(old=[257, 258], new=[257]))
        self.assertEqual(spec["source"], self.args["frontend"])
        self.assertNotIn(str(self.roots["source"]), json.dumps(spec))
        for cfg in self.args["candidates"]:
            chosen = service.resolve(spec["aliases"], cfg["max_model_len"])
            profiles = dict(
                new=ready,
                old=self.args["old"],
                configs=dict(
                    new_optimized=cfg,
                    new_native=case["baseline"],
                    old_best=self.args["old"]["baseline"],
                ),
            )
            parsed = online._settings(dict(preflight=dict(profiles=profiles)))
            self.assertEqual(parsed["aliases"], chosen)
            self.assertEqual(parsed["stop_ids"], spec["stop_ids"])
            for name, side, layout in (
                ("old_best", "source", self.args["old"]["baseline"]),
                ("new_native", "target", case["baseline"]),
                ("new_optimized", "target", cfg),
            ):
                model = str(self.roots[side])
                card = dict(
                    id=model, root=model, parent=None, max_model_len=layout["max_model_len"]
                )
                self.assertEqual(chosen[name], digest(card))
        with self.assertRaises(ValueError):
            service.resolve(spec["aliases"], 4096)

    def test_explicit_supervisor_is_frozen_and_legacy_settings_are_not_reclassified(self):
        builtin = self.build()
        external = self.build(supervisor="external")
        self.assertEqual(external["concurrent_validation"]["supervisor"], "external")
        self.assertNotEqual(digest(builtin), digest(external))
        with self.assertRaisesRegex(ValueError, "existing service contract"):
            self.build(case=external)
        for value in (None, False, [], "auto"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "supervisor"):
                self.build(supervisor=value)
        legacy = dict(external["concurrent_validation"])
        del legacy["supervisor"]
        self.assertIsNone(service.check_supervisor(legacy, [{"dp": 2}]))
        for value in (True, 1.0, None, 2):
            with self.subTest(dp=value), self.assertRaisesRegex(ValueError, "DP1"):
                service.check_supervisor(builtin["concurrent_validation"], [{"dp": value}])

    def test_real_file_preflight_binds_357_rows_and_prices_each_layout(self):
        # Local tiny weight files exercise the real planning code. No execution grant.
        native = self.args["case"]["baseline"]
        layouts = [dict(native, max_model_len=n) for n in (16384, 16128)]
        case = self.build(candidates=layouts)
        old = self.args["old"]
        arms = sample_plan()["arms"]
        for name, role in online.prep.ROLES.items():
            info = self.manifests[online.prep.SIDES[role]]
            arms[name].update(
                tokenizer_sha256=info["tokenizer_bundle_sha256"],
                model_sha256=info["weights_sha256"],
            )
        base = online.fixed.plan(arms, scope="offline_engine")
        profiles = dict(
            new=case,
            old=old,
            configs=dict(new_native=native, new_optimized=layouts[0], old_best=old["baseline"]),
        )
        prepared = online.prep.prepare(
            base, profiles, new=self.roots["target"], old=self.roots["source"], verify_weights=True
        )
        pre = prepared["preflight"]
        self.assertTrue(pre["engine_inputs_checked"])
        self.assertTrue(all(len(item["requests"]) == 357 for item in pre["tokens"].values()))
        reviews = []
        for cfg in layouts:
            profile = deepcopy(pre["profiles"])
            profile["configs"]["new_optimized"] = cfg
            plan = dict(
                base, preflight=online.prep._build(base, profile, pre["tokens"], pre["manifests"])
            )
            rule = online.review(plan, **online._settings(plan))
            reviews.append(rule)
            self.assertEqual(rule["stop_ids"], dict(new=[257], old=[257, 258]))
            self.assertEqual(
                online.commitment(plan),
                dict(
                    concurrent_review_sha256=digest(rule), concurrent_reserve_ns=48 * 120 * online.S
                ),
            )
            self.assertEqual(online.Matrix(plan, rule).next_job()["arm"], "new_native")
        self.assertNotEqual(
            reviews[0]["aliases"]["new_optimized"], reviews[1]["aliases"]["new_optimized"]
        )
        with self.assertRaises(ValueError):
            online.Matrix(plan, reviews[0])

    def test_one_alias_for_shared_length_and_exact_patch(self):
        cfg = self.args["candidates"][0]
        ready = self.build(
            candidates=[cfg, dict(cfg, prefill_chunk=512)], patch_sha256=digest("patch")
        )
        spec = ready["concurrent_validation"]
        self.assertEqual(spec["patch_sha256"], digest("patch"))
        self.assertIsInstance(spec["aliases"]["new_optimized"], str)
        with self.assertRaises(ValueError):
            self.build(case=ready, candidates=[cfg])
        for bad in ({"08192": digest("bad")}, {"8192": "0" * 64}, {"8192": True}):
            with self.assertRaises(ValueError):
                service.resolve(dict(spec["aliases"], new_optimized=bad), 8192)

    def test_explicit_replica_roles_are_not_silently_removed_or_inferred(self):
        case, old = self.args["case"], self.args["old"]
        for profile in (case, old):
            profile["model"]["architecture"] = "qwen3_5"
            profile["hardware"].update(devices=2, tp_group_size=2)
        case["baseline"].update(tp=2)
        old["baseline"].update(dp=2)
        candidate = dict(case["baseline"], tp=1, dp=2)
        # Isolate reviewed layout selection from the two small Qwen3 checkpoint fixtures.
        with patch.object(service, "_model", return_value=(131072, [257])):
            for profile, key in ((old, "coordinated_dp"), (case, "target_replicas")):
                with self.assertRaises(ValueError):
                    self.build(candidates=[candidate], supervisor="external")
                profile[key] = True
            with self.assertRaisesRegex(ValueError, "DP1"):
                self.build(candidates=[case["baseline"]])
            ready = self.build(candidates=[candidate], supervisor="external")
            old.pop("coordinated_dp")
            old["baseline"].update(tp=2, dp=1)
            # A later candidate still has to work, even if its context and alias coincide.
            with self.assertRaisesRegex(ValueError, "DP1"):
                self.build(candidates=[case["baseline"], candidate])
            self.assertEqual(candidate["dp"], 2)
        self.assertEqual(ready["concurrent_validation"]["supervisor"], "external")
        self.assertIs(ready["target_replicas"], True)
        self.assertEqual(ready["baseline"]["dp"], 1)

    def test_no_stale_prices_time_or_layout(self):
        case = self.args["case"]
        cfg = self.args["candidates"][0]
        for kw in (
            dict(case=dict(case, price={})),
            dict(case=dict(case, rewrite_reserves_sha256=digest("old"))),
            dict(case=dict(case, profile_batch_sha256=digest("batch"))),
            dict(session_s=True),
            dict(cleanup_s=0),
            dict(timeout_s=111),
            dict(patch_sha256="bad"),
            dict(candidates=[]),
            dict(candidates=[dict(cfg, max_model_len=131073)]),
            dict(candidates=[dict(cfg, prefix_cache=1)]),
            dict(candidates=[dict(cfg, dp=2)]),
            dict(frontend=dict(self.args["frontend"], sources={})),
            dict(source=self.roots["target"]),
        ):
            with self.subTest(field=next(iter(kw))), self.assertRaises(ValueError):
                self.build(**kw)

    def test_cached_manifest_does_not_hide_changed_stop_or_checkpoint_identity(self):
        with patch.object(checkpoint, "inventory", side_effect=AssertionError):
            self.build(manifests=self.manifests)
            bad = deepcopy(self.manifests)
            bad["source"]["weights_sha256"] = digest("other")
            with self.assertRaises(ValueError):
                self.build(manifests=bad)
            index = self.roots["source"] / "model.safetensors.index.json"
            original = index.read_bytes()
            index.write_bytes(original + b" ")
            with self.assertRaises(ValueError):
                self.build(manifests=self.manifests)
            index.write_bytes(original)
            (self.roots["source"] / "generation_config.json").write_text('{"eos_token_id":257}')
            with self.assertRaises(ValueError):
                self.build(manifests=self.manifests)

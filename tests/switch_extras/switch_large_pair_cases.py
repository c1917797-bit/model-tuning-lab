"""Cross the former CPU ceiling with real local files, never a service."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from switch_checkpoint_cases import weights, write
from switch_large_layout_cases import fixture
from switch_rewrite_tokenizer_cases import make_bundle, CONFIG

ROOT = Path(__file__).resolve().parents[2]


class LocalPair(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "private"
        self.src, self.dst = (self.root / name for name in ("source", "target"))
        path = patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path])
        path.start()
        self.addCleanup(path.stop)
        import switch_pair_run as flow

        self.flow = flow

    def test_auto_27b_config_index_and_missing_shards(self):
        for d in (self.src, self.dst):
            d.mkdir()
            write(d / "config.json", fixture())
        with patch.object(self.flow.engines, "load", side_effect=AssertionError):
            a = self.flow.run(self.src, self.dst, self.out)
            summary = self.flow.summary(a)
            self.assertEqual(summary["scope"], "large_offline")
            self.assertEqual(summary["layouts"]["target"]["estimated_parameters"], 27781427952)
            self.assertIsNone(summary["layouts"]["target"]["actual_parameters"])
            self.assertEqual(summary["action"], "need_checkpoints")
            self.assertGreater(summary["capacity"]["candidates"], 0)
            self.assertFalse(summary["quality_evidence"] or summary["performance_evidence"])
            self.assertEqual(self.flow.run(self.src, self.dst, self.out, replay=a["sha256"]), a)
            write(
                self.dst / "model.safetensors.index.json",
                {"weight_map": {"bad": "model.safetensors"}},
            )
            self.assertEqual(
                self.flow.summary(self.flow.run(self.src, self.dst, self.out))["action"],
                "review_index",
            )
            with self.assertRaises(ValueError):
                self.flow.run(self.src, self.dst, self.out, replay=a["sha256"])
            (self.src / "model.safetensors").write_bytes(b"partial")
            with self.assertRaises((ValueError, KeyError)):
                self.flow.run(self.src, self.dst, self.out)

    def test_full_files_above_cpu_limit_without_forward(self):
        # Two 655360 x 4 embeddings alone exceed the tiny CPU executor limit.
        for d in (self.src, self.dst):
            make_bundle(d)
            write(d / "config.json", dict(CONFIG, vocab_size=655360))
            weights(d, vocab_size=655360)
        with (self.dst / "model.safetensors").open("r+b") as f:
            f.seek(-4, 2)
            f.write(bytes([0, 0, 128, 63]))
        with patch.object(self.flow.engines, "load", side_effect=AssertionError):
            stored = self.flow.run(
                self.src, self.dst, self.out, source_id=["old", "a"], target_id=["new", "b"]
            )
        summary = self.flow.summary(stored)
        self.assertEqual(summary["scope"], "large_offline")
        self.assertTrue(summary["weights_checked"])
        self.assertEqual(summary["tokenizer"], "encoded")
        self.assertEqual(summary["action"], "review_provenance")
        self.assertGreater(summary["layouts"]["target"]["actual_parameters"], 5_000_000)
        pair = stored["record"]["facts"]["intake"]
        self.assertFalse(pair["same_weight_content"])
        rehearsal = stored["record"]["facts"]["rehearsal"]
        self.assertEqual(len(rehearsal["design"]["prompts"]), 357)
        self.assertEqual(
            rehearsal["template"]["arms"]["new_native"]["model_sha256"],
            pair["manifests"]["target"]["weights_sha256"],
        )
        self.assertIsNone(rehearsal["template"]["arms"]["old_best"]["runtime_sha256"])
        self.assertEqual(pair["fixed_batch_benchmark"]["rows"], 357)
        self.assertFalse(summary["performance_evidence"] or summary["quality_evidence"])

    def test_pinned_rehearsal_single_inventory_and_no_implicit_measurements(self):
        import switch_arch
        import switch_checkpoint as ck
        from switch_trial import digest
        from switch_large_evidence import SCHEMA
        from switch_rewrite_metrics_cases import sample_plan

        arms = sample_plan()["arms"]
        profiles = dict(configs={})
        refs = {}
        for role, d in (("old", self.src), ("new", self.dst)):
            make_bundle(d)
            weights(d, vocab_size=CONFIG["vocab_size"])
            if role == "new":
                with (d / "model.safetensors").open("r+b") as f:
                    f.seek(-4, 2)
                    f.write(bytes([0, 0, 128, 63]))
            info = ck.inventory(d)
            arch = switch_arch.inspect_config(d)
            refs["source" if role == "old" else "target"] = ck.pin(info, role, "local")
            case = profiles[role] = json.loads((ROOT / "configs/switch_joint.json").read_bytes())
            case.pop("evidence")
            case["hardware"].update(devices=1, tp_group_size=1)
            case["model"] = dict(
                name=role,
                framework="local-test",
                architecture="qwen3",
                structure=arch["features"],
                **{
                    k: info[k]
                    for k in (
                        "config_sha256",
                        "weight_index_sha256",
                        "parameter_count",
                        "max_position_embeddings",
                        "dtype",
                    )
                },
            )
            case["baseline"].update(tp=1, max_model_len=16384, max_num_batched_tokens=16384)
            for name in arms:
                if name.startswith(role):
                    arms[name].update(
                        model_sha256=info["weights_sha256"],
                        tokenizer_sha256=info["tokenizer_bundle_sha256"],
                    )
                    profiles["configs"][name] = case["baseline"].copy()
        case["checkpoints"] = refs
        catalog = dict(
            source_sha256=arch["sha256"],
            target_sha256=arch["sha256"],
            checkpoints_sha256=digest(refs),
            reviewed=True,
            evidence="test files only",
            cost_unit="hours",
            interactions=[],
            options={"reuse": dict(mode="reuse", cost=0, covers=arch["nodes"])},
        )
        args = dict(
            case=self.root / "case.json",
            catalog=self.root / "catalog.json",
            evidence=self.root / "engine.json",
        )
        write(args["case"], case)
        write(args["catalog"], catalog)
        doc = dict(schema=SCHEMA, profiles=profiles, arms=arms)
        write(args["evidence"], doc)
        pin = hashlib.sha256(args["evidence"].read_bytes()).hexdigest()
        with patch.object(ck, "inventory", wraps=ck.inventory) as scan:
            rec = self.flow.run(self.src, self.dst, self.out, evidence_sha256=pin, **args)
        self.assertEqual(scan.call_count, 2)
        facts = rec["record"]["facts"]
        self.assertEqual(
            facts["action"], "need_performance_receipts", facts["transition"].get("reason")
        )
        self.assertEqual(len(facts["plan"]["prompts"]), 357)
        self.assertFalse(self.flow.summary(rec)["performance_evidence"])
        self.assertEqual(
            self.flow.run(
                self.src, self.dst, self.out, replay=rec["sha256"], evidence_sha256=pin, **args
            ),
            rec,
        )
        from switch_large_evidence import read, _plan, _screened

        rank = dict(
            synthetic_trace=False,
            observations=[dict(hard_failures=[])],
            requests=[dict(treatment=profiles["configs"]["new_optimized"])],
            profile_binding="standalone",
        )
        _screened(dict(ranking=rank), facts["plan"])
        for bad in (
            dict(rank, synthetic_trace=True),
            dict(rank, requests=[]),
            dict(rank, requests=[dict(treatment=dict(tp=17))]),
        ):
            with self.assertRaises(ValueError):
                _screened(dict(ranking=bad), facts["plan"])

        write(args["evidence"], dict(doc, passed=True))
        for bad in (pin, hashlib.sha256(args["evidence"].read_bytes()).hexdigest()):
            with self.assertRaises(ValueError):
                read(args["evidence"], bad)
        entry = facts["transition"]
        tokens = facts["plan"]["preflight"]["tokens"]
        for mutation in ("wrong_weights", "wrong_control", "wrong_hardware", "wrong_stop"):
            obj = deepcopy(doc)
            proofs = deepcopy(tokens)
            if mutation == "wrong_weights":
                for n in ("new_optimized", "new_native"):
                    obj["arms"][n]["model_sha256"] = digest("different")
            elif mutation == "wrong_control":
                obj["profiles"]["configs"]["old_best"]["batch"] = 16
            elif mutation == "wrong_hardware":
                obj["profiles"]["old"]["hardware"]["devices"] = 4
            else:
                proofs["old"]["stop_contract"] = dict(stop_ids=[17])
            with self.assertRaises(ValueError):
                _plan(obj, case, catalog, entry, dict(source=self.src, target=self.dst), proofs)

    def test_negative_feedback_is_scoped_and_replayed(self):
        import switch_large_feedback as fb
        from switch_trial import digest

        cfg, other = dict(tp=2), dict(tp=4)
        plan = dict(
            preflight=dict(profiles=dict(configs=dict(new_optimized=cfg))),
            arms=dict(new_optimized=dict(runtime_sha256=digest("engine"))),
        )
        facts = dict(
            context=dict(pair=digest("one")),
            action="quality_veto",
            plan=plan,
            performance=dict(
                observation=dict(task_sha256=digest("task")),
                status="passed",
                passed=True,
                veto=False,
                checks=[],
                reasons=[],
            ),
            quality=dict(status="regression", veto=True, passed=False),
            search=dict(candidates=[cfg, other]),
            ranking=None,
        )
        cold = fb.ledger(self.out, facts, None, inspect_only=True)
        self.assertEqual(cold["previous_runs"], 0)
        self.assertFalse((self.out / digest(facts["context"])).exists())
        a = fb.ledger(self.out, facts, None)
        later = deepcopy(facts)
        later["performance"]["observation"] = None
        later["action"] = "need_performance_receipts"
        preview = fb.ledger(self.out, later, None, inspect_only=True)
        self.assertEqual(preview["withheld_configs"], [digest(cfg)])
        b = fb.ledger(self.out, later, None)
        decision = b["record"]["decision"]
        self.assertEqual(preview, decision)
        self.assertEqual(decision["previous_runs"], 1)
        self.assertEqual(decision["available_configs"], [digest(other)])
        self.assertEqual(decision["action"], "review_previous_failure")
        self.assertEqual(fb.ledger(self.out, later, None), b)
        self.assertEqual(fb.ledger(self.out, facts, a["sha256"]), a)
        later["ranking"] = dict(next_request=dict(treatment=cfg))
        self.assertIsNone(fb.ledger(self.out, later, None)["record"]["decision"]["next_request"])
        later["ranking"] = dict(next_request=dict(treatment=other))
        self.assertIsNotNone(fb.ledger(self.out, later, None)["record"]["decision"]["next_request"])
        later["context"]["pair"] = digest("two")
        self.assertEqual(fb.ledger(self.out, later, None)["record"]["decision"]["previous_runs"], 0)
        a["record"]["decision"]["feedback"]["veto"] = False
        write(self.out / digest(facts["context"]) / "00000000.json", a)
        with self.assertRaises(ValueError):
            fb.ledger(self.out, facts, None)

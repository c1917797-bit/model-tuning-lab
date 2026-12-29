"""Hybrid attention admission, source attribution and model switch counterexamples."""

from copy import deepcopy
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_arch as arch
    import switch_transition as transition
    import switch_profile as profile
    import switch_attribution as attribution
    import switch_state_trace as state
    import switch_upstream as upstream
    import switch_adaptation as adaptation
    import switch_joint as joint
    from switch_hybrid_cpu import norm_catalog
    from switch_trial import digest
finally:
    sys.path.pop(0)


class HybridTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(
            model_type="qwen3_next",
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=3,
            head_dim=8,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=24,
            decoder_sparse_step=1,
            mlp_only_layers=[0],
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=8,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            layer_types=["linear_attention", "full_attention", "linear_attention"],
        )
        self.src = self.root / "source.json"
        self.src.write_text(json.dumps(self.cfg))

    def test_sparse_schedule_changes_invalidate_ffn(self):
        before = arch.inspect_config(self.src)
        for k, v in (
            ("decoder_sparse_step", 2),
            ("norm_topk_prob", False),
            ("mlp_only_layers", [1]),
            ("num_experts_per_tok", 1),
        ):
            with self.subTest(key=k):
                dst = self.root / "target.json"
                dst.write_text(json.dumps(dict(self.cfg, **{k: v})))
                self.assertNotEqual(
                    before["signatures"]["ffn"], arch.inspect_config(dst)["signatures"]["ffn"]
                )

    def test_wrong_order_cannot_reduce_stage_cache(self):
        a = arch.inspect_config(self.src)
        wrong = list(reversed(sorted(self.cfg["layer_types"])))
        case = json.loads((ROOT / "configs/switch_joint.json").read_bytes())
        case["model"].update(
            architecture="qwen3_next",
            structure=a["features"],
            config_sha256=a["sha256"],
            layer_types=wrong,
        )
        catalog = dict(
            reviewed=True,
            cost_unit="hours",
            evidence="offline",
            source_sha256=a["sha256"],
            target_sha256=a["sha256"],
            interactions=[],
            options=dict(layout=dict(covers=a["nodes"], mode="adapt", kind="interface", cost=1)),
        )
        self.assertEqual(transition.assess(case, self.src, self.src, catalog)["action"], "reject")
        case["state_probe"] = dict(
            weights_sha256=digest(4),
            input_sha256=digest(1),
            prompt_tokens=2,
            decode_steps=3,
            repeats=3,
            vocab_size=128,
        )
        with self.assertRaisesRegex(ValueError, "layout"):
            state.freeze(case, self.cfg["layer_types"])

    def test_upstream_work_cannot_remap_a_role_after_cover(self):
        item = dict(name="full", route="interface", covers=["attention"])
        cfg = dict(
            upstream_source_sha256=upstream.SOURCE,
            options={"full": {"interfaces": {"attention": upstream.spec("attention")}}},
        )
        work = dict(selected=[item], resumable=True, **upstream.freeze([item], cfg))
        binding = upstream.bindings(work)
        binding["checks"]["full"]["interfaces"]["attention"] = upstream.spec("model")
        with self.assertRaisesRegex(ValueError, "upstream role"):
            adaptation._check_bindings(self.root, work, binding)
        wrong = deepcopy(work)
        wrong["upstream_interfaces"]["full"]["attention"] = upstream.spec("cache")
        with self.assertRaisesRegex(ValueError, "binding"):
            upstream.bindings(wrong)
        cfg["options"]["full"]["interfaces"]["attention"] = upstream.spec("cache")
        with self.assertRaisesRegex(ValueError, "upstream role"):
            upstream.freeze([item], cfg)
        path = self.root / upstream.FILENAME
        path.write_text("raise RuntimeError('must never import the snapshot')")
        with self.assertRaisesRegex(ValueError, "changed upstream source"):
            upstream.draft(self.src, self.src, path, {})

    def analyze(self, *rows):
        header = "Device_id,Kernel Name,OP Type,Kernel Type,Start Time(us),Duration(us),Input Shapes,Input Data Types,Synthetic\n"
        for i, (label, shape, types) in enumerate(rows):
            header += f'0,{label},{label},AI_VECTOR_CORE,{i * 50},50,"{shape}",{types},true\n'
        (self.root / "kernel_details.csv").write_text(header)
        return profile.analyze(self.root, expected_ranks=1)

    def test_plain_norm_and_gated_norm_must_not_share_an_alias(self):
        raw = ("RmsNormGated", "20,128;20,128;128", "FLOAT;FLOAT;FLOAT")
        pure = ("RmsNorm", "20,128;128", "FLOAT;FLOAT")
        r = self.analyze(raw, pure)
        self.assertEqual(len(r["hotspots"]), 2)
        hot = {h["label"]: h for h in r["hotspots"]}
        self.assertEqual(hot["rms_norm_gated"]["shape"], [20, 128])
        self.assertEqual(hot["rms_norm_gated"]["exclusive_fraction"], 0.5)
        self.assertIsNone(hot["rmsnorm"]["shape"])
        for third in (
            ("20,128;20,128;8", "FLOAT;FLOAT;FLOAT"),
            ("20,128;20,128;128", "BF16;BF16;FP32"),
            ("4,128;4,128;128", "FLOAT;FLOAT;FLOAT"),
        ):
            with self.subTest(third=third):
                h = self.analyze(raw, (raw[0], *third))["hotspots"][0]
                self.assertIsNone(h["shape"])

    def test_attribution_needs_explicit_source(self):
        r = self.analyze(("RmsNormGated", "4,128;4,128;128", "FLOAT;FLOAT;FLOAT"))
        doc = dict(
            schema="switch-events/v1",
            synthetic=True,
            clock="correlated_ns",
            profile_sha256=r["evidence_sha256"],
            span_ns=50000,
            events=[
                dict(
                    id="norm",
                    rank=0,
                    label="rms_norm_gated",
                    kind="compute",
                    start_ns=0,
                    end_ns=50000,
                    deps=[],
                )
            ],
            sources=[
                dict(
                    label="rms_norm_gated",
                    shape=[4, 128],
                    dtype="float32",
                    path="@model",
                    sha256=digest(3),
                    line=1,
                )
            ],
        )
        f = self.root / "events.json"
        f.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "explicit model source"):
            attribution.attribute(r, f)
        fake = self.root / "model.py"
        fake.write_text("a=1")
        with self.assertRaisesRegex(ValueError, "source drift"):
            attribution.attribute(r, f, model_path=fake)

    def _two_phase_trace(self, folder):
        source = folder / upstream.FILENAME
        trace = self.root / "profile"
        trace.mkdir()
        (trace / "kernel_details.csv").write_text(
            "Device_id,Kernel Name,OP Type,Kernel Type,Start Time(us),Duration(us),Input Shapes,Input Data Types,Synthetic\n"
            '0,RmsNormGated,RmsNormGated,AI_VECTOR_CORE,0,50,"20,128;20,128;128",FLOAT;FLOAT;FLOAT,true\n'
            '0,RmsNormGated,RmsNormGated,AI_VECTOR_CORE,50,50,"4,128;4,128;128",FLOAT;FLOAT;FLOAT,true\n'
        )
        (trace / "steps.csv").write_text(
            "step,start_us,end_us,phase,tokens\n0,0,50,prefill,5\n1,50,100,decode,1\n"
        )
        r = profile.analyze(trace, expected_ranks=1)
        shapes = dict(prefill=[20, 128], decode=[4, 128])
        doc = dict(
            schema="switch-events/v1",
            synthetic=True,
            clock="correlated_ns",
            profile_sha256=r["evidence_sha256"],
            span_ns=100000,
            events=[
                dict(
                    id=str(i),
                    rank=0,
                    label="rms_norm_gated",
                    kind="compute",
                    phase=("prefill", "decode")[i],
                    start_ns=i * 50000,
                    end_ns=(i + 1) * 50000,
                    deps=["0"] if i else [],
                )
                for i in range(2)
            ],
            sources=[
                dict(
                    label="rms_norm_gated",
                    shape=shapes,
                    dtype="float32",
                    path="@model",
                    sha256=upstream.SOURCE,
                    line=81,
                )
            ],
        )
        sidecar = trace / "events.json"
        sidecar.write_text(json.dumps(doc))
        r["attribution"] = attribution.attribute(r, sidecar, model_path=source)
        self.assertEqual(r["attribution"]["source_map"][0]["calls"], 2)
        paired = r["attribution"]["source_map"][0]["phase_evidence"]
        for phase in ("prefill", "decode"):
            self.assertEqual(paired[phase]["critical_ns"], 50000)
            self.assertEqual(paired[phase]["task_ns"], [50000])
        wrong = deepcopy(doc)
        wrong["events"][1]["phase"] = "prefill"
        invalid_sidecar = trace / "bad-events.json"
        invalid_sidecar.write_text(json.dumps(wrong))
        with self.assertRaisesRegex(ValueError, "phase"):
            attribution.attribute(r, invalid_sidecar, model_path=source)
        self.assertIsNone(r["hotspots"][0]["shape"])
        catalogs = {name: norm_catalog(folder, dims) for name, dims in shapes.items()}
        cfg = folder / "target" / "config.json"
        invalid = dict(catalogs, decode=catalogs["prefill"])
        with self.assertRaisesRegex(ValueError, "phase-specific"):
            joint.operator(trace, r, source, invalid, cfg)
        self.assertFalse((trace / "operator-prefill").exists())
        self.assertFalse((trace / "graph-prefill.json").exists())
        report = joint.operator(trace, r, source, catalogs, cfg)
        self.assertEqual(report["action"], "review_patch_binding")
        self.assertFalse((trace / "delivery").exists())
        for phase, name in (("prefill", "20x128"), ("decode", "4x128")):
            self.assertEqual(
                (trace / ("operator-" + phase) / "manifest.json").read_bytes(),
                (folder / ("op-" + name) / "manifest.json").read_bytes(),
            )

    def test_hybrid_cpu_switch_and_mutated_rollback(self):
        try:
            if importlib.metadata.version("transformers") != "4.57.6":
                self.skipTest("requires audited Transformers 4.57.6")
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("optional local Transformers")
        folder = self.root / "hybrid"

        def run(*cmd, ok=True):
            env = dict(
                os.environ,
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                HF_HUB_DISABLE_TELEMETRY="1",
                USE_TF="0",
                USE_FLAX="0",
            )
            p = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", *cmd],
                cwd=ROOT,
                env=env,
                capture_output=True,
                encoding="utf-8",
                timeout=120,
            )
            self.assertEqual(p.returncode == 0, ok, p.stderr)
            return json.loads(p.stdout) if ok else p.stderr

        args = ("scripts/switch_qwen_cpu.py", "--hybrid", "--operator-probe")
        report = run(*args, "--out", folder)
        data = report["hybrid"]
        self.assertEqual(data["operator"]["hits"], {"20x128": 2, "4x128": 6})
        self.assertEqual(data["operator"]["fallback"], 0)
        self.assertTrue(data["operator"]["rollback"])
        self.assertEqual(data["cache_bytes"]["total"], 52224)
        self.assertEqual(data["calls"]["Qwen3NextGatedDeltaNet"], 48)
        self.assertFalse(report["device_requested"] or report["deployment_permitted"])

        def read(name):
            return json.loads((folder / name).read_bytes())

        case = read("case.json")
        proposal = self.root / "proposed.json"
        result = run(
            "scripts/switch_loop.py",
            "upstream",
            "--source",
            folder / "source",
            "--target",
            folder / "target",
            "--model",
            folder / upstream.FILENAME,
            "--costs",
            folder / "costs.json",
            "--case",
            folder / "case.json",
            "--out",
            proposal,
        )
        self.assertEqual(result["action"], "review_catalog")
        self.assertEqual(json.loads(proposal.read_bytes()), read("draft.json"))
        self.assertFalse(read("draft.json")["reviewed"])
        self._two_phase_trace(folder)
        self.assertEqual(
            transition.assess(case, folder / "source", folder / "target", read("draft.json"))[
                "action"
            ],
            "reject",
        )
        processes = read("processes.json")
        changed = deepcopy(processes)
        changed["enabled"]["events"][-1]["stats"] = dict(cpu=0, npu=0, fallback=0)
        (folder / "processes.json").write_text(json.dumps(changed))
        self.assertIn("rollback counters differ", run(*args, "--replay", folder, ok=False))
        (folder / "processes.json").write_text(json.dumps(processes))
        traces = read("operator-states.json")
        traces["restored"]["steps"][1]["layers"][0]["recurrent"]["sha256"] = digest("tampered")
        (folder / "operator-states.json").write_text(json.dumps(traces))
        self.assertIn("rollback differ", run(*args, "--replay", folder, ok=False))

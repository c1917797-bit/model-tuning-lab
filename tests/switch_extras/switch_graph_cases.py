"""CPU-only projection graph extraction, matching and negative controls."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "switch_graph"
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_graph as graph
    import switch_rewrite as rewrite
    import switch_codegen as codegen
finally:
    sys.path.pop(0)


class AlternateGate(nn.Module):
    """Trusted live instance with a different width and computation order."""

    def __init__(self):
        super().__init__()
        self.up_proj = nn.Linear(6, 12, bias=False)
        self.gate_proj = nn.Linear(6, 12, bias=False)
        self.down_proj = nn.Linear(12, 6, bias=False)

    def forward(self, x):
        up = self.up_proj(x)
        return self.down_proj(F.silu(self.gate_proj(x)) * up)


class GateNameCollision(nn.Module):
    def __init__(self):
        super().__init__()
        self.selected_gate = nn.Linear(6, 12, bias=False)
        self.up_proj = nn.Linear(6, 12, bias=False)

    def forward(self, x):
        return F.silu(self.selected_gate(x)) * self.up_proj(x)


class GraphTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "modeling.py"
        self.catalog = json.loads((EXAMPLE / "catalog.json").read_text())

    def write(self, source, inputs=None):
        self.path.write_text(source)
        self.catalog["source_sha256"] = graph._read(self.path)[1]
        if inputs is not None:
            self.catalog["inputs"] = inputs

    def test_example_cpu_reference(self):
        # Only the reviewed, checked-in fixture is imported for this test.
        sys.path.insert(0, str(ROOT))
        try:
            from examples.switch_graph.modeling import GatedBlock
        finally:
            sys.path.pop(0)
        report = graph.analyze(EXAMPLE / "modeling.py", EXAMPLE / "catalog.json")
        self.assertEqual(report["plan"]["cost"], 4.25)
        self.assertEqual(
            report["generation_tasks"],
            [
                dict(
                    kind="silu_mul",
                    node="n3",
                    dtype="float32",
                    shape=[16, 64],
                    graph_sha256=report["graph_sha256"],
                )
            ],
        )
        self.assertEqual(report["framework_tasks"][-1]["depends_on"], ["fuse@n3"])
        self.assertFalse(report["deployment_permitted"])
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(7)
            mod = GatedBlock().eval()
            x = torch.randn(16, 8)
            y = mod.down_proj(torch.nn.functional.silu(mod.gate_proj(x)) * mod.up_proj(x))
            self.assertEqual(list(y.shape), report["nodes"][-1]["shape"])
            self.assertTrue(torch.equal(y, mod(x)))

    def test_milp_interaction_and_no_cover(self):
        self.catalog["interactions"] = [["fuse", "down", None]]
        out = graph.analyze(EXAMPLE / "modeling.py", self.catalog)
        self.assertEqual(out["plan"]["cost"], 5)
        self.assertEqual(out["generation_tasks"], [])
        self.catalog["interactions"].append(["scale", "down", None])
        out = graph.analyze(EXAMPLE / "modeling.py", self.catalog)
        self.assertIsNone(out["plan"])
        self.assertEqual(out["gaps"][0]["reason"], "no_verified_feasible_cover")
        del self.catalog["options"]["down"]
        self.catalog["interactions"] = []
        out = graph.analyze(EXAMPLE / "modeling.py", self.catalog)
        self.assertEqual(out["gaps"][0]["op"], "linear:down_proj")
        self.assertEqual(out["framework_tasks"], [])

    def test_selected_fx_region_and_rollback(self):
        report = graph.analyze(EXAMPLE / "modeling.py", self.catalog)
        pkg = self.path.with_name("package")
        (task,) = report["generation_tasks"]
        codegen.generate(task, pkg)
        result = rewrite.verify_rewrite(report, pkg)
        self.assertTrue(result["rollback"] and result["activated"])
        self.assertEqual(result["dispatch"], {"cpu": 3, "npu": 0, "fallback": 1})
        self.assertEqual(result["node"], task["node"])
        wrong = self.path.with_name("other")
        codegen.generate(dict(task, node="n2"), wrong)
        with self.assertRaisesRegex(ValueError, "chosen region"):
            rewrite.verify_rewrite(report, wrong)
        report["plan"]["selected"].clear()
        with self.assertRaisesRegex(ValueError, "pinned"):
            rewrite.verify_rewrite(report, pkg)

    def test_exception_restores_forward(self):
        import runpy

        fixture = runpy.run_path(str(EXAMPLE / "modeling.py"))["GatedBlock"]()
        original = fixture.forward
        report = graph.analyze(EXAMPLE / "modeling.py", self.catalog)
        (task,) = report["generation_tasks"]
        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            with rewrite._rewrite(fixture, report, task, torch.mul):
                self.assertNotEqual(fixture.forward, original)
                raise RuntimeError("deliberate failure")
        self.assertEqual(fixture.forward, original)
        self.assertNotIn("forward", vars(fixture))

    def test_apply_caller_owned_model_and_failure_rollback(self):
        self.catalog.update(
            class_name="AlternateGate", inputs={"x": [3, 6]}, source_sha256=graph._read(__file__)[1]
        )
        report = graph.analyze(__file__, self.catalog)
        (task,) = report["generation_tasks"]
        pkg = self.path.with_name("alternate")
        codegen.generate(task, pkg)
        model = AlternateGate().eval()
        original = model.forward
        x = torch.linspace(-1, 1, 18).reshape(3, 6)
        ref = model(x)
        with self.assertRaisesRegex(RuntimeError, "caller failure"):
            with rewrite.applied(model, report, pkg) as stats:
                torch.testing.assert_close(model(x), ref, atol=2e-6, rtol=2e-6)
                self.assertEqual(stats["cpu"], 1)
                raise RuntimeError("caller failure")
        self.assertEqual(model.forward, original)
        self.assertTrue(torch.equal(model(x), ref))
        # A failed context must release the operator namespace for the next request.
        with rewrite.applied(model, report, pkg) as stats:
            model(x[:1])
            self.assertEqual(stats["fallback"], 1)
        model.up_proj = nn.Linear(6, 24, bias=False).eval()
        with self.assertRaisesRegex(ValueError, "FX region drift"):
            with rewrite.applied(model, report, pkg):
                self.fail("mismatched width was accepted")
        self.assertEqual(model.forward, original)

    def test_source_never_runs(self):
        marker = self.path.with_name("do-not-write")
        self.write(f"open({str(marker)!r}, 'w')\n" + (EXAMPLE / "modeling.py").read_text())
        graph.analyze(self.path, self.catalog)
        self.assertFalse(marker.exists())
        self.path.write_text(self.path.read_text() + "\n# drift")
        with self.assertRaisesRegex(ValueError, "stale"):
            graph.analyze(self.path, self.catalog)

    def test_existing_module_name_and_incomplete_selection(self):
        self.catalog.update(
            class_name="GateNameCollision",
            inputs={"x": [3, 6]},
            source_sha256=graph._read(__file__)[1],
        )
        self.catalog["options"]["gate"]["pattern"][0] = "linear:selected_gate"
        report = graph.analyze(__file__, self.catalog)
        (task,) = report["generation_tasks"]
        pkg = self.path.with_name("collision")
        codegen.generate(task, pkg)
        model = GateNameCollision().eval()
        x = torch.linspace(-1, 1, 18).reshape(3, 6)
        ref = model(x)
        with self.subTest("missing implementation"):
            partial = dict(report, plan={"selected": ["fuse@n3"]})
            with self.assertRaisesRegex(ValueError, "selection"):
                with rewrite.applied(model, partial, pkg):
                    self.fail("incomplete exact cover was applied")
        with self.subTest("activation name"):
            with rewrite.applied(model, report, pkg) as stats:
                torch.testing.assert_close(model(x), ref, atol=2e-6, rtol=2e-6)
                self.assertEqual(stats["cpu"], 1)
            self.assertTrue(torch.equal(model(x), ref))

    def test_removing_activation_cannot_bypass_hook(self):
        class Instrumented(nn.Module):
            def __init__(self):
                super().__init__()
                self.act = nn.SiLU()

            def forward(self, x, y):
                return self.act(x) * y

        model = Instrumented().eval()
        model.act.register_forward_hook(lambda module, inputs, out: out + 1)
        report = dict(
            inputs={"x": [1], "y": [1]},
            output="n1",
            nodes=[
                dict(id="n0", op="silu", inputs=["$x"], shape=[1]),
                dict(id="n1", op="mul", inputs=["n0", "$y"], shape=[1]),
            ],
        )
        with self.assertRaisesRegex(ValueError, "activation has hooks"):
            with rewrite._rewrite(model, report, {"node": "n1"}, torch.mul):
                self.fail("activation hook removed")
        self.assertNotIn("forward", vars(model))

    def test_exposed_activation_and_operand_order(self):
        src = (
            "import torch.nn.functional as F\nclass GatedBlock:\n"
            "    def forward(self, a, b):\n        activation = F.silu(a)\n        return "
        )
        inputs = dict(a=[16, 64], b=[16, 64])
        for expr in ("activation*b + activation", "b*activation", "activation*a"):
            self.write(src + expr, inputs)
            out = graph.analyze(self.path, self.catalog)
            self.assertFalse(any(m.startswith("fuse@") for m in out["matches"]))
            self.assertFalse(out["generation_tasks"])
        self.write(src + "activation*b", inputs)
        self.assertTrue(graph.analyze(self.path, self.catalog)["generation_tasks"])
        self.catalog["inputs"]["b"] = [64]
        with self.assertRaisesRegex(ValueError, "broadcast"):
            graph.analyze(self.path, self.catalog)

    def test_unsupported_python_and_false_alias(self):
        original = (EXAMPLE / "modeling.py").read_text()
        for invalid in (
            original.replace("torch.nn.functional", "not_torch"),
            original.replace(
                "import torch.nn.functional as F", "from .torch.nn import functional as F"
            ),
            original.replace("def __init__(self)", "def __init__(self, nn)"),
            original + "\nF.silu = None",
            original.replace("F.silu(gate)", "F.silu(gate, inplace=True)"),
            original.replace("gate = self.", "if x:\n            gate = self."),
            original.replace("bias=False", "bias=True"),
            original.replace("8, 64", "7, 64"),
        ):
            self.write(invalid)
            with self.subTest(source=invalid[:260]), self.assertRaises(ValueError):
                graph.analyze(self.path, self.catalog)

    def test_generator_cannot_claim_a_plain_multiply(self):
        self.catalog["options"]["fuse"]["pattern"] = ["mul", "$left", "$right"]
        self.catalog["options"]["fuse"]["cost"] = 0
        with self.assertRaisesRegex(ValueError, "generator boundary"):
            graph.analyze(EXAMPLE / "modeling.py", self.catalog)

    def test_config_activations_and_nested_calls(self):
        # A local declaration stub. Its imports are deliberately not available.
        self.write("""from ...activations import ACT2FN
from torch import nn
class GatedBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden = config.hidden_size
        self.up_proj = nn.Linear(self.hidden, config.intermediate_size, bias=False)
        self.gate_proj = nn.Linear(self.hidden, config.intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
    def forward(self, x):
        y = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        return y
""")
        cfg = self.path.with_name("cfg.json")
        cfg.write_text((EXAMPLE / "tiny_config.json").read_text())
        self.catalog["config_sha256"] = graph._read(cfg)[1]
        out = graph.analyze(self.path, self.catalog, config_path=cfg)
        self.assertEqual(out["nodes"][3]["inputs"], ["n1", "n2"])
        self.assertEqual(out["generation_tasks"][0]["shape"], [16, 64])
        cfg.write_text(cfg.read_text().replace("silu", "relu"))
        with self.assertRaisesRegex(ValueError, "activation"):
            graph.analyze(self.path, self.catalog, config_path=cfg)

"""Offline cover selection with synthetic shapes and byte-length stress cases."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "switch_graph"
MODEL = EXAMPLE / "modeling.py"
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_codegen
    import switch_graph
    import switch_joint
    import switch_p0
    import switch_rewrite_dataset as dataset
finally:
    sys.path.pop(0)


class GraphCapacityTests(unittest.TestCase):
    def setUp(self):
        self.catalog = json.loads((EXAMPLE / "catalog.json").read_text(encoding="utf-8"))
        self.catalog["inputs"]["x"] = [16, 4097, 8]

    def test_designated_corpus_keeps_every_width_and_tail_when_a_gate_will_not_fit(self):
        # One synthetic position per UTF-8 byte. No production tokenizer, timing or device.
        raw = dataset.DATA.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), dataset.SHA256)
        lengths = {
            i: len(json.loads(line)["question"].encode("utf-8"))
            for i, line in enumerate(raw.splitlines(), 1)
        }
        main, tail = dataset.schedule(lengths)
        for layout, blocked in (
            ("packed", [(0, 0), (1, 0), (33, 4), (20, 3)]),
            ("padded", [(0, 0), (6, 1), (40, 4), (20, 3)]),
        ):
            for primary, extra, expected in zip(main, tail, blocked):
                batch = primary["batch"]
                for part, count in zip((primary, extra), expected):
                    with self.subTest(layout=layout, batch=batch, tail=part is extra):
                        shapes = []
                        for group in part["groups"]:
                            sizes = [lengths[i] for i in group]
                            dims = [sum(sizes)] if layout == "packed" else [batch, max(sizes)]
                            shapes.append(dims + [64])
                        fits = [s for s in shapes if switch_codegen.supports_silu_mul_shape(s)]
                        over = [s for s in shapes if s not in fits]
                        self.assertEqual(len(over), count)
                        # Solve both sides nearest the limit, including supplemental groups.
                        for choices, edge, cost in ((fits, max, 4.25), (over, min, 5)):
                            if not choices:
                                continue
                            self.catalog["inputs"]["x"] = edge(choices)[:-1] + [8]
                            report = switch_graph.analyze(MODEL, self.catalog)
                            self.assertEqual(report["plan"]["cost"], cost)
                            self.assertEqual(len(report["generation_tasks"]), int(choices is fits))
                            self.assertFalse(report["deployment_permitted"])

    def test_adjacent_lengths_at_each_batch_width(self):
        # The fixture expands the last dimension from 8 to 64.
        for batch in (1, 5, 8, 16):
            limit = 4194304 // (batch * 64)
            for length in (limit - 1, limit, limit + 1):
                with self.subTest(batch=batch, length=length):
                    self.catalog["inputs"]["x"] = [batch, length, 8]
                    report = switch_graph.analyze(MODEL, self.catalog)
                    plan = report["plan"]
                    if length <= limit:
                        self.assertNotIn("excluded", report)
                        self.assertEqual(plan["cost"], 4.25)
                        self.assertIn("fuse@n3", plan["selected"])
                        (task,) = report["generation_tasks"]
                        self.assertEqual(task["shape"], [batch, length, 64])
                    else:
                        self.assertEqual(plan["cost"], 5)
                        self.assertEqual(report["excluded"], {"fuse@n3": "generator_capacity"})
                        self.assertEqual(report["gaps"], [])
                        self.assertEqual(report["generation_tasks"], [])
                        self.assertCountEqual(
                            plan["selected"],
                            ["gate@n0", "up@n1", "down@n4", "activate@n2", "scale@n3"],
                        )
                        deps = {t["id"]: t["depends_on"] for t in report["framework_tasks"]}
                        self.assertEqual(deps["down@n4"], ["scale@n3"])
                        self.assertEqual(deps["scale@n3"], ["activate@n2", "up@n1"])

    def test_one_element_boundary_is_per_match_not_per_catalog_entry(self):
        source = """from torch import nn
import torch.nn.functional as F
class GatedBlock(nn.Module):
    def __init__(self):
        self.down_proj = nn.Linear(2, 1, bias=False)
    def forward(self, a, b, c):
        first = F.silu(a) * b
        return F.silu(self.down_proj(first)) * c
"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "modeling.py"
            path.write_text(source, encoding="utf-8")
            self.catalog["source_sha256"] = switch_graph._read(path)[1]
            for n in (4194303, 4194304, 4194305):
                with self.subTest(elements=n):
                    self.catalog["inputs"] = {"a": [n, 2], "b": [n, 2], "c": [n, 1]}
                    report = switch_graph.analyze(path, self.catalog)
                    blocked = {"fuse@n1": "generator_capacity"}
                    if n <= 4194304:
                        (task,) = report["generation_tasks"]
                        self.assertEqual(task["node"], "n4")
                        self.assertEqual(report["plan"]["cost"], 4.25)
                    else:
                        blocked["fuse@n4"] = "generator_capacity"
                        self.assertEqual(report["generation_tasks"], [])
                        self.assertEqual(report["plan"]["cost"], 5)
                    self.assertEqual(report["excluded"], blocked)

    def test_reuse_with_the_same_pattern_remains_eligible_under_pair_constraints(self):
        options = self.catalog["options"]
        options["existing"] = dict(options["fuse"], mode="reuse", cost=1.5)
        for fee, winner, price in ((0.25, "existing@n3", 4.75), (None, "scale@n3", 5)):
            with self.subTest(fee=fee):
                self.catalog["interactions"] = [["fuse", "down", 0.25], ["existing", "down", fee]]
                report = switch_graph.analyze(MODEL, self.catalog)
                self.assertEqual(report["excluded"], {"fuse@n3": "generator_capacity"})
                self.assertIn(winner, report["plan"]["selected"])
                self.assertEqual(report["plan"]["cost"], price)
                self.assertEqual(report["gaps"], [])
                self.assertEqual(report["generation_tasks"], [])

    def test_no_alternative_identifies_the_blocked_fusion_root(self):
        del self.catalog["options"]["activate"]
        del self.catalog["options"]["scale"]
        report = switch_graph.analyze(MODEL, self.catalog)
        self.assertIsNone(report["plan"])
        self.assertEqual(report["excluded"], {"fuse@n3": "generator_capacity"})
        self.assertIn(
            ("n3", "generator_capacity"), [(g.get("node"), g["reason"]) for g in report["gaps"]]
        )
        self.assertEqual(report["generation_tasks"], [])
        self.assertEqual(report["framework_tasks"], [])

    def test_unrelated_missing_implementation_is_the_only_open_gap(self):
        del self.catalog["options"]["down"]
        self.catalog["interactions"] = []
        report = switch_graph.analyze(MODEL, self.catalog)
        self.assertIsNone(report["plan"])
        self.assertEqual(report["excluded"], {"fuse@n3": "generator_capacity"})
        self.assertEqual(
            [(g.get("node"), g["reason"]) for g in report["gaps"]],
            [("n4", "no_reviewed_match")],
        )

    def test_joint_hotspot_follows_only_a_matching_source_and_shape(self):
        site = switch_graph.analyze(MODEL, self.catalog)["matches"]["fuse@n3"]
        signature = dict(label="silu_mul", shape=[16, 4097, 64], dtype="float32")
        src = dict(
            signature,
            sha256=self.catalog["source_sha256"],
            line=site["source_line"],
            critical_fraction=0.1,
        )
        hot = dict(signature, ranks=1, family="compute", exclusive_fraction=0.2)
        profile = dict(
            dominant="compute",
            expected_ranks=1,
            hotspots=[hot],
            attribution=dict(
                source_map=[src], dominant="compute", span_ns=100, removable_chain_ns=10
            ),
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            for key, value in (("line", 99), ("sha256", "0" * 64), ("shape", [16, 4096, 64])):
                with self.subTest(key=key), tempfile.TemporaryDirectory() as work:
                    source = dict(src, **{key: value})
                    if key == "shape":
                        hot["shape"] = value
                    profile["attribution"]["source_map"] = [source]
                    op = switch_joint.operator(Path(work), profile, MODEL, self.catalog)
                    self.assertEqual(op["action"], "review_graph_or_layout")
            hot.update(signature)
            profile["attribution"]["source_map"] = [src]
            op = switch_joint.operator(path, profile, MODEL, self.catalog)
            self.assertEqual(op["action"], "review_existing_cover")
            self.assertEqual(op["selection"]["cost"], 5)
            self.assertEqual(op["excluded"], {"fuse@n3": "generator_capacity"})
            self.assertFalse(op["deployment_permitted"])
            self.assertEqual(list(path.iterdir()), [path / "graph.json"])

    def test_prepare_returns_complete_fallback_without_generating_a_package(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            result = switch_p0.prepare(MODEL, self.catalog, None, out)
            self.assertEqual(result["unresolved"], [])
            self.assertEqual(result["packages"], [])
            self.assertEqual(result["plan"]["cost"], 5)
            self.assertFalse(result["device_requested"] or result["deployment_permitted"])
            self.assertEqual(list(out.iterdir()), [out / "graph.json"])
            report = json.loads((out / "graph.json").read_text(encoding="utf-8"))
            self.assertEqual(report["excluded"], {"fuse@n3": "generator_capacity"})
            self.assertEqual(report["plan"], result["plan"])


if __name__ == "__main__":
    unittest.main()

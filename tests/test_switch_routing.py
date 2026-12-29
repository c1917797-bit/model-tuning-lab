"""Verify that the model switch actions resolve to existing maintainer skills."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import check_skill_acceptance as routing
finally:
    sys.path.pop(0)


class SwitchRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = routing.catalog()

    def test_decision_owners_and_evidence_boundaries(self):
        cases = {
            "chicaihong01-host-maintenance": ("verify cch910", "核验 cch910"),
            "ascend-architecture-fit": ("model switch cover", "模型接入最小代价覆盖"),
            "ascend-performance-optimization": ("model switch lookahead", "模型切换两步前瞻"),
            "ascend-inference-tuning-loop": ("model switch loop", "模型切换闭环",
                                             "model switch p0", "模型切换零卡开发"),
            "mst-experience-ingestion": ("model switch feedback", "模型切换经验反馈"),
            "ascend-npu-environment-orientation": ("核对推理环境指纹",),
            "ascend-benchmark-evidence": ("验收性能收益",),
            "ascend-model-quality-evaluation": ("质量回归测试",),
        }
        for owner, requests in cases.items():
            for request in requests:
                with self.subTest(request=request):
                    actual = routing.select(self.entries, request, "scripts/switch_loop.py")
                    self.assertEqual(actual, [owner])

    def test_feedback_is_scoped_and_distinct_from_acceptance(self):
        request = "model switch feedback"
        for path in ("scripts/switch_p0.py", "scripts/switch_memory.py"):
            self.assertEqual(routing.select(self.entries, request, path), ["mst-experience-ingestion"])
        self.assertEqual(routing.select(self.entries, request, "scripts/unrelated.py"), [])
        self.assertEqual(
            routing.select(self.entries, request + " + 验收性能收益", "scripts/switch_loop.py"),
            ["ascend-benchmark-evidence", "mst-experience-ingestion"],
        )

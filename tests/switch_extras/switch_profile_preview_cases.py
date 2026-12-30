"""Only replace the public file source. Reopen both local tokenizers and run the actual planner."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import unittest
from unittest.mock import patch

import switch_ascend_calibration_cases as fx


class Preview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Pair(fx.Calibration):
            _class_cleanups = []

        cls.addClassCleanup(Pair.doClassCleanups)
        Pair.setUpClass()
        cls.pair = Pair

    def setUp(self):
        import switch_profile_preview as preview

        self.module = preview
        case = deepcopy(self.pair.bundle["case"])
        cfg = dict(case["baseline"], tp=1, dp=2)
        self.draft = dict(
            case=case,
            case_sha256=preview.digest(case),
            action="review_inputs",
            treatments=[cfg],
            old=self.pair.options["old"],
        )
        self.paths = dict(source=self.pair.root / "old", target=self.pair.root / "new")
        self.rows = [f"x{i:02d}" for i in range(30)]
        self.rows.extend("b" * n + f"{i:02d}" for n in (2, 3, 4, 5) for i in range(16))
        stub = patch.object(preview.screen, "load", return_value=(self.rows, dict(purpose="test")))
        stub.start()
        self.addCleanup(stub.stop)

    def test_default_preserves_cross_tokenizer_disagreement(self):
        report = self.module.preview(**self.paths, draft=self.draft, paths={})
        self.assertEqual(report["matching_sequences"], [0] * 4)
        self.assertFalse(
            report["workload_changed"] or report["approved"] or report["device_requested"]
        )
        self.assertEqual(report["selected_lengths"], [3] * 4)
        self.assertEqual([r["dp"] for r in report["layouts"]], [1, 2])
        self.assertNotIn("x00", json.dumps(report))

    def test_cli_changes_diagnostics_only(self):
        output = StringIO()
        folder = self.pair.root / "preview.json"
        folder.write_text(json.dumps(self.draft))
        args = ["--draft", str(folder), "--lengths", "4", "5", "6", "7"]
        for k, v in self.paths.items():
            args += ["--" + k, str(v)]
        for k in self.module.screen.PINS:
            args += ["--" + k.replace("_", "-"), "dummy"]
        with redirect_stdout(output):
            self.module.main(args)
        result = json.loads(output.getvalue())
        self.assertTrue(result["workload_changed"])
        self.assertEqual(result["matching_sequences"], [1, 5, 8, 16])
        self.assertEqual(sorted(result["selected_lengths"]), [4, 5, 6, 7])
        self.assertFalse(
            result["quality_evidence"] or result["timing_measured"] or result["approved"]
        )
        self.assertEqual(json.loads(folder.read_bytes()), self.draft)

    def test_reject_priced_draft_wrong_tokenizer_and_impossible_length(self):
        def run():
            self.module.preview(**self.paths, draft=self.draft, paths={})

        orig = deepcopy(self.draft)
        self.draft["case"]["price"] = {}
        self.draft["case_sha256"] = self.module.digest(self.draft["case"])
        with self.assertRaisesRegex(ValueError, "unpriced"):
            run()
        self.draft = deepcopy(orig)
        self.draft["case"]["checkpoints"]["source"]["tokenizer_bundle_sha256"] = self.module.digest(
            "foreign"
        )
        self.draft["case_sha256"] = self.module.digest(self.draft["case"])
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            run()
        with self.assertRaises(ValueError):
            self.module.preview(**self.paths, draft=orig, paths={}, lengths=[3, 3, 3, 222])

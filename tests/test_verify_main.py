"""Negative controls for offline entry-point checks."""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import verify_main
finally:
    sys.path.pop(0)


class GuideTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.guide = self.root / "guide.md"
        scoped = patch.object(verify_main, "GUIDES", ("guide.md",))
        scoped.start()
        self.addCleanup(scoped.stop)

    def check(self, text):
        self.guide.write_text(text, encoding="utf-8")
        return verify_main.check_guides(self.root, "refs/tags/archive/current")

    def test_local_links_and_examples(self):
        (self.root / "two words.md").touch()
        self.assertEqual(self.check(
            "[ok](two%20words.md#section) [online](https://example.org)\n"
            "```sh\ngit fetch --no-tags origin tag archive/current\n"
            "[example](placeholder.md)\n```\n"), 1)

    def test_missing_and_outside_links_fail(self):
        for href in ("gone.md", "../"):
            with self.subTest(href=href), self.assertRaisesRegex(ValueError, "guide.md:1"):
                self.check(f"[bad]({href})")

    def test_historical_name_allowed_but_obsolete_fetch_fails(self):
        self.assertEqual(self.check("Earlier snapshot `archive/old`."), 0)
        with self.assertRaisesRegex(ValueError, "retired fetch target"):
            self.check("```sh\ngit fetch --no-tags origin tag archive/old\n```")

    def test_unclosed_example_fails(self):
        with self.assertRaisesRegex(ValueError, "unclosed"):
            self.check("```sh\ngit status")

    def test_paper_result_links_match_tagged_files(self):
        root = verify_main.ROOT
        guide = (root / "docs/ACTIVE_WORKSTREAMS.md").read_text(encoding="utf-8")
        block = guide.split("## 论文结论\n", 1)[1].split("\n## ", 1)[0]
        rows = [line for line in block.splitlines() if line.startswith("| [")]
        self.assertTrue(rows, "Missing paper result links")
        seen = set()
        for row in rows:
            match = re.search(
                r"\(https://github\.com/c1917797-bit/model-tuning-lab/blob/"
                r"([a-f0-9]{40})/([^)]+)\).*\| `([a-z0-9-]+)` \|$", row)
            self.assertIsNotNone(match, row)
            commit, path, suffix = match.groups()
            self.assertNotIn(suffix, seen)
            seen.add(suffix)
            tag = f"refs/tags/paper-result/{suffix}"
            actual = subprocess.check_output(
                ["git", "--no-replace-objects", "rev-parse", "--verify", tag + "^{commit}"],
                cwd=root, text=True).strip()
            self.assertEqual(actual, commit, tag)
            kind = subprocess.check_output(
                ["git", "--no-replace-objects", "cat-file", "-t", f"{commit}:{path}"],
                cwd=root, text=True).strip()
            self.assertEqual(kind, "blob", path)

    def test_empty_suite_fails(self):
        with patch.object(verify_main, "SUITES", (str(self.root),)):
            with self.assertRaisesRegex(RuntimeError, "No tests"):
                verify_main.run_tests()

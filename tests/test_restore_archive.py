"""Read the pinned archive in place. Confine write tests to disposable bare repos."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "restore_archive.py"
TAG = "refs/tags/archive/history-20261218"
QWEN = "refs/tags/archive/qwen-20261218"
DASC = "refs/tags/checkpoint/dasc-qwen36-scheduler-awareness-validated-20260916"


def git(root, *args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=root).decode().strip()


def run_tool(root, *args, succeeds=True):
    result = subprocess.run([sys.executable, "-B", str(SCRIPT), *args],
                            cwd=root, capture_output=True, text=True, encoding="utf-8")
    if (result.returncode == 0) != succeeds:
        raise AssertionError((args, result.stdout, result.stderr))
    return result.stdout if succeeds else result.stderr


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        git(self.root, "init", "--quiet", "--bare")
        # Only the aggregate ref is exposed. No changes are made to the source repo.
        objects = git(ROOT, "rev-parse", "--path-format=absolute", "--git-path", "objects")
        (self.root / "objects/info/alternates").write_bytes((objects + "\n").encode("utf-8"))
        git(self.root, "update-ref", TAG, git(ROOT, "rev-parse", TAG))

    def test_inventory_and_read_only_resolution(self):
        listing = run_tool(self.root, "--list").splitlines()
        self.assertEqual(len(listing), 73)
        self.assertEqual(sum(row.startswith("refs/heads/") for row in listing), 8)
        entry = json.loads(run_tool(self.root, "--resolve", QWEN))
        self.assertEqual(entry["oid"], "4b61222fcbc7a6c9ec642faa240bef21e49db912")
        self.assertEqual(entry["commit"], git(self.root, "rev-parse", TAG + "^3"))
        self.assertEqual(git(self.root, "for-each-ref", "--format=%(refname)"), TAG)

    def test_direct_and_annotated_restore(self):
        branch = "refs/heads/work/hypic-independent-20261013"
        run_tool(self.root, "--restore", branch, DASC)
        self.assertEqual(git(self.root, "rev-parse", branch), git(self.root, "rev-parse", TAG + "^1^1"))
        self.assertEqual(git(self.root, "rev-parse", DASC), "86c7ea9933978b830290cdb72cfed397d2c52c78")
        self.assertEqual(git(self.root, "cat-file", "-t", DASC), "tag")

    def test_conflict_and_unknown_name_are_atomic(self):
        git(self.root, "update-ref", QWEN, git(self.root, "rev-parse", TAG + "^1"))
        before = git(self.root, "show-ref")
        for other in (QWEN, "refs/heads/main"):
            run_tool(self.root, "--restore", DASC, other, succeeds=False)
            self.assertEqual(before, git(self.root, "show-ref"))

    def test_missing_and_changed_archive_fail_closed(self):
        git(self.root, "update-ref", "-d", TAG)
        self.assertIn("git fetch", run_tool(self.root, "--verify", succeeds=False))
        git(self.root, "update-ref", TAG, git(ROOT, "rev-parse", TAG + "^2"))
        self.assertIn("identity", run_tool(self.root, "--verify", succeeds=False))


if __name__ == "__main__":
    unittest.main()

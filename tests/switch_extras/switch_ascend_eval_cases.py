"""Synthetic local public corpora; never run Docker, a model or submitted code."""

import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_ascend_eval as ev

digest = ev.digest


def _entry(i):
    return dict(
        task_id="HumanEval/" + str(i),
        prompt='def task(arg):\n    """Example."""\n',
        entry_point="task",
        test="def check(f):\n    assert f(1) == 1",
        canonical_solution="    return ignored_reference\n",
    )


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.qa = self.root / "HumanEval.jsonl.gz"
        raw = "\n".join(json.dumps(_entry(i)) for i in range(164))
        self.qa.write_bytes(gzip.compress(raw.encode()))

    def test_original_mmlu_archive_directory_and_57_subjects(self):
        root = self.root / "data"
        test = root / "test"
        dev = root / "dev"
        dev.mkdir(parents=True)
        test.mkdir()
        archive = self.root / "data.tar"
        self.assertEqual(len(set(ev.SUBJECTS)), 57)
        q, r = divmod(14042, 57)
        for i, k in enumerate(ev.SUBJECTS):
            (test / f"{k}_test.csv").write_bytes(b'"Has, comma?",a,b,c,d,D\r\n' * (q + int(i < r)))
            (dev / f"{k}_dev.csv").write_bytes(b"Demo,a,b,c,d,A\n" * 5)
        with tarfile.open(archive, "w") as tar:
            tar.add(root, arcname="data")
        pin = ev.dataset_sha256("mmlu", test)
        self.assertEqual(pin, ev.dataset_sha256("mmlu", self.root))
        rows = ev.load("mmlu", test, expected_sha256=pin)
        self.assertEqual(
            rows, ev.load("mmlu", archive, expected_sha256=sha256(archive.read_bytes()).hexdigest())
        )
        self.assertEqual(len(rows), 14042)
        prompt, label = ev.build_case("mmlu", rows[0])
        self.assertEqual(label, "D")
        self.assertEqual(prompt.count("Answer: A"), 5)
        self.assertTrue(prompt.endswith("Has, comma?\nA. a\nB. b\nC. c\nD. d\nAnswer:"))
        scored = ev.score("mmlu", rows, ["D\n"] * 14041 + ["A and D"])
        self.assertEqual(scored["correct"], 14041)
        self.assertEqual(len(scored["category_scores"]), 57)
        self.assertAlmostEqual(scored["score"], 14041 / 14042)
        (dev / "abstract_algebra_dev.csv").write_text("different")
        with self.assertRaisesRegex(ValueError, "different public"):
            ev.load("mmlu", root, expected_sha256=pin)

    def test_zero_shot_single_csv_and_likelihood_are_explicit(self):
        p = self.root / "anatomy_test.csv"
        p.write_bytes(b"Question,a,b,c,d,B\n")
        with self.assertRaisesRegex(ValueError, "57"):
            ev.load("mmlu", p)
        rows = ev.load("mmlu", p, complete=False, shots=0)
        self.assertEqual(ev.build_case("mmlu", rows[0])[0].count("Answer:"), 1)
        self.assertEqual(ev.score("mmlu", rows, ["B or C"])["outcomes"], [False])
        ll = [dict(A=-1.0, B=-0.5, C=-1.1, D=-7.2)]
        self.assertEqual(ev.score_choices(rows, ll)["outcomes"], [True])
        ll[0]["A"] = float("nan")
        with self.assertRaises(ValueError):
            ev.score_choices(rows, ll)

    def test_tar_traversal_is_never_extracted(self):
        p = self.root / "unknown.tar"
        with tarfile.open(p, "w") as tar:
            f = tarfile.TarInfo("../bad")
            f.size = 1
            tar.addfile(f, io.BytesIO(b"x"))
        with self.assertRaisesRegex(ValueError, "tar member"):
            ev.load("mmlu", p)
        self.assertFalse((self.root / "bad").exists())

    def test_humaneval_keeps_raw_prefix_and_hides_solution(self):
        rows = ev.load(
            "humaneval", self.qa, expected_sha256=ev.dataset_sha256("humaneval", self.qa)
        )
        self.assertEqual(len(rows), 164)
        prompt, reference = ev.build_case("humaneval", rows[-1])
        self.assertEqual(prompt, _entry(163)["prompt"])
        self.assertNotIn("def check", prompt)
        self.assertNotIn("canonical_solution", rows[-1])
        self.assertTrue(ev.bound_sha(reference))
        self.qa.write_text(json.dumps(_entry(0)))
        with self.assertRaisesRegex(ValueError, "164"):
            ev.load("humaneval", self.qa)

    def test_no_sandbox_no_execution_even_for_correct_text(self):
        rows = ev.load("humaneval", self.qa)
        with patch.object(ev.subprocess, "run", side_effect=AssertionError):
            with self.assertRaises(ev.SandboxUnavailable):
                ev.score("humaneval", rows, ["    return arg\n"] * len(rows))
            with self.assertRaises(ValueError):
                ev.RunscSandbox(image="python:latest", authorize=digest)
            guard = ev.RunscSandbox(
                image="python@sha256:" + digest("image"), authorize=lambda req: False
            )
            with self.assertRaises(ev.SandboxUnavailable):
                ev.score("humaneval", rows, ["    return arg\n"] * len(rows), sandbox=guard)

    def test_judge_boundaries_timeout_and_reused_evidence(self):
        identity = dict(
            runner_sha256=digest(8),
            policy_sha256=digest(9),
            isolated=True,
            network=False,
            writable_host=False,
            timeout_s=3,
        )
        seen = []

        def judge(case):
            self.assertEqual(case["request_sha256"], digest(case["request"]))
            self.assertEqual(case["prompt"], _entry(0)["prompt"])
            seen.append(case["request_sha256"])
            return dict(
                request_sha256=case["request_sha256"],
                isolation_sha256=digest(identity),
                status=["passed", "failed", "timed_out"][(len(seen) - 1) % 3],
                evidence_sha256=digest(len(seen)),
            )

        sandbox = ev.TrustedJudge(identity=identity, authorize=digest, evaluate=judge)
        rows = ev.load("humaneval", self.qa)[:3]
        result = ev.score("humaneval", rows, ["identical raw response"] * 3, sandbox=sandbox)
        self.assertEqual(result["outcomes"], [True, False, False])
        self.assertAlmostEqual(result["pass_at_1"], 1 / 3)
        self.assertEqual(len(set(seen)), 3)
        stale = ev.TrustedJudge(
            identity=identity,
            authorize=digest,
            evaluate=lambda p: dict(judge(p), evidence_sha256=digest("stale")),
        )
        with self.assertRaises(ev.SandboxUnavailable):
            ev.score("humaneval", rows, ["a", "b", "c"], sandbox=stale)

    def test_never_run_a_fallback_and_bind_completed_check_marker(self):
        row = ev.load("humaneval", self.qa)[0]
        judge = ev.RunscSandbox(image="p@sha256:" + digest(3), authorize=digest)
        output = "untrusted fixture marker"

        def inspect(cmd, **opts):
            self.assertNotIn(output, " ".join(cmd))
            for flag in (
                "--runtime=runsc",
                "--network=none",
                "--pull=never",
                "--read-only",
                "--cap-drop=ALL",
                "--user=65534:65534",
            ):
                self.assertIn(flag, cmd)
            payload = json.loads(opts["input"])
            self.assertEqual(payload["completion"], output)
            opts["stdout"].write(payload["request_sha256"].encode())
            return SimpleNamespace(returncode=90)

        with patch.object(Path, "is_socket", return_value=True):
            with patch.object(ev.subprocess, "run", side_effect=inspect):
                self.assertEqual(judge.judge(row, output)["status"], "passed")
            for code in (90, 0, 125):
                with patch.object(
                    ev.subprocess, "run", return_value=SimpleNamespace(returncode=code)
                ) as call:
                    with self.assertRaises(ev.SandboxUnavailable):
                        judge.judge(row, output)
                    self.assertEqual(call.call_count, 1)


if __name__ == "__main__":
    unittest.main()

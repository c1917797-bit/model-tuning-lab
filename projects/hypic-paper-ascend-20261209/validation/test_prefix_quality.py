"""Synthetic files only. No model, network connection or evaluation run."""
from contextlib import redirect_stdout
from http.client import IncompleteRead
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import prefix_quality as quality


def sample(i):
    return dict(_id=f"id-{i}", question=f"Question {i}", context="test", answer="A",
                difficulty="easy" if i < 43 else "hard",
                choice_A="first", choice_B="second", choice_C="third", choice_D="fourth")


def response(rid, answer="A", reason="stop", tokens=8, cache=None):
    usage = dict(prompt_tokens=23000, completion_tokens=tokens)
    if cache is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cache}
    text = f"<think>答案是D</think>The correct answer is ({answer})"
    choice = dict(message=dict(role="assistant", content=text), finish_reason=reason)
    return quality.encode(dict(id=rid, choices=[choice], usage=usage))


class QualityTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "sample.json"
        self.plan = self.root / "ensemble.json"
        self.data.write_bytes(quality.encode([sample(i) for i in range(129)]))

    def inputs(self, n=128):
        ids = [f"id-{i}" for i in range(n)]
        groups = [ids] if n == 127 else [ids[:-1], ids[:126] + ids[127:]]
        ensemble = dict(union_ids=ids, candidates=[dict(ids=g) for g in groups],
                        source_sha256=quality.sha(self.data.read_bytes()),
                        prompt_sha256=quality.sha(quality.ais.LONGBENCH_PROMPT.encode()))
        self.plan.write_bytes(quality.encode(ensemble))
        return quality.prepare(self.data, self.plan, "qwen38-27b", 16, 3)

    def test_exact_chat_and_ais_first_option(self):
        config, _, bodies = self.inputs()
        prompt = quality.ais.LONGBENCH_PROMPT.format(**sample(0))
        self.assertEqual(len(bodies), 128)
        self.assertEqual(json.loads(bodies[0]), dict(
            model="qwen38-27b", messages=[dict(role="user", content=prompt)], ignore_eos=False,
            max_tokens=1024, stream=False, temperature=0, seed=0, chat_template_kwargs={"enable_thinking": False}))
        row = quality.parse(config["cases"][0], response("rid", cache=0), 200, None)
        self.assertTrue(row["correct"])
        self.assertEqual(row["prediction"], "A")
        self.assertEqual(row["response_id"], "rid")
        self.assertEqual((row["prompt_tokens"], row["cached_tokens"]), (23000, 0))
        self.assertEqual(row["cache_observation"], "reported_zero")

    def test_truncation_cache_missing_and_errors_are_distinct(self):
        case = self.inputs()[0]["cases"][0]
        truncated = quality.parse(case, response("rid", reason="length", tokens=1024), 200, None)
        self.assertIsNone(truncated["error"])
        self.assertFalse(truncated["natural_stop"])
        self.assertEqual(truncated["cache_observation"], "unknown")
        positive = quality.parse(case, response("other", cache=768), 200, None)
        self.assertEqual(positive["cache_observation"], "reported_positive")
        for raw, status, error in ((response("x"), 503, None), (response("x"), 200, "timeout"),
                                   (response("x", reason="error"), 200, None),
                                   (response("x", reason="length"), 200, None),
                                   (response("x", cache=99999), 200, None), (b"{", 200, None)):
            bad = quality.parse(case, raw, status, error)
            self.assertTrue(bad["error"])
            report = quality.summarize([truncated, positive, bad])
            self.assertIsNone(report["accuracy_pct"])
            self.assertEqual((report["truncated"], report["errors"]), (1, 1))

    def test_incomplete_read_saves_partial_body_without_retry(self):
        config, _, bodies = self.inputs()
        with patch.object(quality, "HTTPConnection") as factory:
            connection = factory.return_value
            response_mock = connection.getresponse.return_value.__enter__.return_value
            response_mock.status = 200
            response_mock.read.side_effect = IncompleteRead(b"partial", 44)
            row = quality.send(8080, self.root, config["cases"][0], bodies[0])
            self.assertIn("IncompleteRead", row["error"])
            self.assertEqual((self.root / "000.body").read_bytes(), b"partial")
            connection.request.assert_called_once_with("POST", "/v1/chat/completions", bodies[0],
                                                       {"Content-Type": "application/json"})

    def test_invalid_source_order_and_candidate_rejected(self):
        self.inputs()
        original = self.plan.read_bytes()
        for case in ("order", "duplicate", "omission", "source", "template"):
            obj = json.loads(original)
            if case == "order":
                obj["union_ids"].reverse()
            if case == "duplicate":
                obj["candidates"][1]["ids"][0] = obj["candidates"][1]["ids"][1]
            if case == "omission":
                obj["candidates"].pop()
            if case == "source":
                obj["source_sha256"] = "modified"
            if case == "template":
                obj["prompt_sha256"] = "modified"
            self.plan.write_bytes(quality.encode(obj))
            with self.subTest(case=case), self.assertRaises(ValueError):
                quality.prepare(self.data, self.plan, "qwen38-27b", 32, 3)

    def fixtures(self, n):
        config, raw, _ = self.inputs(n)
        paths = (self.root / "A", self.root / "B")
        for arm in paths:
            arm.mkdir()
            quality.save(arm / "config.json", dict(config, url="http://127.0.0.1:8888"))
            (arm / "ensemble.json").write_bytes(raw)
            summary = {}
            for name in quality.phases(3):
                folder = arm / name
                folder.mkdir()
                rows = []
                count = 2 if name == "smoke" else n
                for i, case in enumerate(config["cases"][:count]):
                    yes = i < 64 if arm.name == "A" else i < 63
                    if i == 127 and arm.name == "B":
                        yes = True
                    answer = ("A" if yes else "B") if name != "smoke" else "D"
                    reply = response(f"{arm.name}-{name}-{i}", answer, cache=0)
                    (folder / f"{i:03d}.body").write_bytes(reply)
                    rows.append(dict(quality.parse(case, reply, 200, None), start_ns=20, end_ns=40))
                # Concurrent completions can arrive in any order.
                (folder / "details.jsonl").write_bytes(b"".join(quality.encode(r) + b"\n" for r in reversed(rows)))
                summary[name] = quality.summarize(rows)
            quality.save(arm / "summary.json", summary)
        return paths

    def test_score_all_lists_without_smoke_or_missing_rows(self):
        a, b = self.fixtures(128)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(quality.main(["score", str(a), str(b)]), 0)
        report = json.loads(out.getvalue())
        self.assertFalse(report["historical_verified"])
        self.assertEqual(report["worker_hits"], "unverified")
        self.assertEqual(report["union"]["all"]["n_per_round"], 128)
        first, second = report["candidates"]
        scores = first["scores"]["all"]
        self.assertEqual(scores["n_per_round"], 127)
        self.assertAlmostEqual(scores["loss_pp"], 100 / 127)
        self.assertAlmostEqual(scores["relative_loss_pct"], 100 / 64)
        self.assertTrue(scores["within_1pp"])
        self.assertFalse(scores["within_1pct_relative"])
        self.assertEqual(first["scores"]["easy"]["n_per_round"], 43)
        self.assertEqual(first["scores"]["hard"]["n_per_round"], 84)
        self.assertEqual(scores["rounds"][0]["right_to_wrong"], ["id-63"])
        self.assertEqual(second["scores"]["all"]["loss_pp"], 0)
        self.assertEqual(report["candidate_ranges"]["all"]["loss_pp"], dict(min=0, max=100 / 127))
        path = a / "round-02" / "details.jsonl"
        path.write_bytes(b"\n".join(path.read_bytes().splitlines()[:-1]))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            quality.read_run(a)

    def test_single_127_and_response_tampering(self):
        a, b = self.fixtures(127)
        report = quality.score(a, b)
        self.assertEqual(len(report["candidates"]), 1)
        self.assertEqual(report["union"], report["candidates"][0]["scores"])
        self.assertEqual(report["candidates"][0]["omitted"], [])
        (b / "round-03" / "004.body").write_bytes(response("edited"))
        with self.assertRaisesRegex(ValueError, "receipt mismatch"):
            quality.read_run(b)


if __name__ == "__main__":
    unittest.main()

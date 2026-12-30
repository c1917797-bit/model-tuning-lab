"""Use real, tiny local ByteLevel tokenizers. No engine, external data or code execution."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_rewrite_cost_cases as prices
import switch_rewrite_preflight_cases as fx
import switch_rewrite_quality_cases as quality

with patch.object(sys, "path", [str(fx.ROOT / "scripts"), *sys.path]):
    import switch_ascend_context as context
    import switch_ascend_eval as ev


public, digest = context.public, context.digest


class Context(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = patch.object(sys, "path", [str(fx.ROOT / "scripts"), *sys.path])
        env.start()
        cls.addClassCleanup(env.stop)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        arms, profiles = fx.prepare_test(cls.root)
        cls.roots = {"source": cls.root / "old", "target": cls.root / "new"}
        for side, role in (("source", "old"), ("target", "new")):
            root = cls.roots[side]
            template = role + "{{messages[0].content}}" + ("suffix" if side == "source" else "")
            (root / "chat_template.jinja").write_text(template, encoding="utf-8")
            (root / "generation_config.json").write_text('{"eos_token_id":257}', encoding="utf-8")
            inv = fx.switch_checkpoint.inventory(root)
            for name in arms:
                if fx.prep.ROLES[name] == role:
                    arms[name]["tokenizer_sha256"] = inv["tokenizer_bundle_sha256"]
        base = fx.q.plan(arms, scope="cpu_diagnostic")
        cls.plan = fx.prep.prepare(base, profiles, old=cls.roots["source"], new=cls.roots["target"])
        cls.price = prices.example_price(cls.plan)
        _, paths = quality.inputs(cls.root)
        cls.paths = {k: v for k, v in paths.items() if k != "business"}
        code = cls.root / "test.jsonl"
        code.write_text(
            "".join(
                json.dumps(
                    dict(
                        task_id=f"HumanEval/{i}",
                        prompt=f"def f{i}():\n    ",
                        test="raise AssertionError('no execution')",
                        entry_point=f"f{i}",
                    )
                )
                + "\n"
                for i in range(164)
            ),
            encoding="utf-8",
        )
        cls.paths["humaneval"] = code

    def request(self, paths=None, *, thinking=False):
        return public.prepare(
            self.paths if paths is None else paths,
            environment_sha256=digest("fixture"),
            model_roots=self.roots,
            thinking=thinking,
        )

    def report(self, request=None, **options):
        return context.inspect_plan(
            self.plan,
            self.request() if request is None else request,
            **dict(dict(roots=self.roots, price=self.price, timeout_s=120), **options),
        )

    def test_exact_rendering_two_tokenizers_partial_sets_and_three_repetitions(self):
        report = self.report()
        self.assertEqual(report["status"], "ready_subset")
        self.assertTrue(report["feasible"])
        self.assertEqual(
            report["pending"], dict(mmlu="missing_dataset", humaneval="missing_sandbox")
        )
        prompt = public.quality._scorer()["build_case"](
            "gsm8k", {"question": "6 times 7", "answer": "#### 42"}
        )[0]
        for name, arm in report["arms"].items():
            row = arm["datasets"]["gsm8k"]
            rendered = "old" + prompt + "suffix" if name == "old_best" else "new" + prompt
            self.assertEqual(row["rendered_sha256"], digest([public.quality.text_pin(rendered)]))
            self.assertEqual(row["required_context"], len(rendered.encode()) + 1024)
            self.assertEqual(row["estimated_wall_ns"], row["round_ns"] * 3)
            expected = 3_000_000 + sum(ds["estimated_wall_ns"] for ds in arm["datasets"].values())
            self.assertEqual(arm["estimated_wall_ns"], expected)
        self.assertFalse(report["device_requested"] or report["quality_measured"])
        self.assertNotIn("6 times 7", json.dumps(report))
        self.assertNotIn(str(self.root), json.dumps(report))
        self.assertEqual(self.report(self.request({}))["status"], "no_runnable_datasets")

    def test_unmodified_long_question_full_output_and_precise_overflow_count(self):
        path = self.root / "long.json"
        rows = json.loads(self.paths["longbenchv2"].read_bytes())
        rows[1]["context"] = "L" * 17000
        path.write_text(json.dumps(rows), encoding="utf-8")
        report = self.report(self.request({"longbenchv2": path}, thinking=True))
        self.assertEqual(report["status"], "capacity_exceeded")
        self.assertFalse(report["feasible"])
        for arm in report["arms"].values():
            row = arm["datasets"]["longbenchv2"]
            self.assertEqual(row["longest_row"], 2)
            self.assertEqual(row["over_limit"], 1)
            self.assertEqual(row["output_limit"], 2048)
            self.assertGreater(row["required_context"], 17000 + 2048)
        self.assertEqual(json.loads(path.read_bytes()), rows)

    def test_raw_code_no_template_or_judgment_and_time_is_per_round(self):
        judge = ev.TrustedJudge(
            identity=dict(
                runner_sha256=digest("runner"),
                policy_sha256=digest("policy"),
                network=False,
                writable_host=False,
                isolated=True,
                timeout_s=1,
            ),
            evaluate=self.fail,
            authorize=self.fail,
        )
        req = self.request({"humaneval": self.paths["humaneval"]})
        report = self.report(req, sandbox=judge, timeout_s=60)
        self.assertEqual(report["status"], "insufficient_time")
        row = report["arms"]["old_best"]["datasets"]["humaneval"]
        self.assertEqual(len(row["segments"]), 6)
        self.assertTrue(all(g["estimated_ns"] < 60 * context.NS for g in row["segments"]))
        self.assertGreater(row["round_ns"], 60 * context.NS)
        self.assertEqual(row["segments"][-1]["last"], 164)
        self.assertEqual(row["required_context"], 1024 + len("def f163():\n    "))
        self.assertFalse(self.report(req, sandbox=judge, timeout_s=600, available_ns=1)["feasible"])
        self.assertTrue(self.report(req, sandbox=judge, timeout_s=600)["feasible"])

    def test_each_side_once_for_multiple_prices_and_reject_drift(self):
        request = self.request()
        entries = [
            dict(plan=self.plan, price=self.price),
            dict(plan=self.plan, price=prices.example_price(self.plan, decode_tps=1)),
        ]
        with patch.object(context.inputs, "_encoder", wraps=context.inputs._encoder) as encode:
            reports = context.inspect_entries(entries, request, roots=self.roots, timeout_s=120)
        self.assertEqual(encode.call_count, 2)
        self.assertEqual([r["status"] for r in reports], ["ready_subset", "insufficient_time"])
        bad = deepcopy(self.price)
        bad["plan_sha256"] = digest("changed")
        with self.assertRaisesRegex(ValueError, "price"):
            self.report(request, price=bad)
        request["spec"]["generation"]["max_output_tokens"] = 1
        with self.assertRaisesRegex(ValueError, "sampling"):
            self.report(request)

    def test_forbidden_template_import_and_unverifiable_runtime(self):
        path = self.root / "bad"
        path.mkdir()
        template = "{% include 'untrusted.py' %}"
        with self.assertRaisesRegex(context.inputs.Unverified, "template_import"):
            context.inputs._render(path, dict(chat_template=template), digest(template))
        with patch.object(context.inputs, "_encoder", side_effect=ImportError):
            report = self.report()
        self.assertEqual(report["status"], "unverifiable")
        self.assertFalse(report["feasible"])
        self.assertIsNone(report["estimated_wall_ns"])

    def test_one_token_mmlu_raw_prefix_and_deadline_equality_are_exact(self):
        tok = self.plan["preflight"]["tokens"]["new"]
        enc = context.inputs._encoder(
            self.roots["target"], tok, self.request()["arm_templates"]["new_native"], False, None
        )
        generation = public._generation(False)
        prompt = "Demo\nA. a\nB. b\nC. c\nD. d\nAnswer:"
        data = context.inputs._measure("mmlu", [prompt], generation, enc, tok["vocab_size"])
        self.assertEqual(data["lengths"], [len(prompt)])
        self.assertTrue(data["raw_prompt"] and data["roundtrip_exact"])
        case, cfg = fx.prep._layout(self.plan["preflight"]["profiles"], "new_native")
        # Half a second of prefill plus half a second of decoding hits the deadline exactly.
        rates = dict(prefill_tps=2 * len(prompt), decode_tps=2, draft_tps=0, group_ns=0)
        row = context._dataset("mmlu", data, case, cfg, tok, generation, rates, 1)
        self.assertEqual(row["required_context"], len(prompt) + 1)
        self.assertEqual(row["required_timeout_s"], 2)
        self.assertIn("round_timeout", row["reasons"])

    def test_unchunked_prefill_overflow_is_independent_from_context(self):
        pre = self.plan["preflight"]
        case, cfg = fx.prep._layout(pre["profiles"], "new_native")
        row = context._dataset(
            "longbenchv2",
            dict(lengths=[8000, 1000], errors=[]),
            dict(case, chunked_prefill=False),
            dict(cfg, max_num_batched_tokens=4096),
            pre["tokens"]["new"],
            public._generation(False),
            context._rates(self.price["arms"]["new_native"]["batches"]),
            300,
        )
        self.assertEqual(row["over_limit"], 0)
        self.assertEqual(row["prefill_over_budget"], 1)
        self.assertIn("token_budget", row["reasons"])

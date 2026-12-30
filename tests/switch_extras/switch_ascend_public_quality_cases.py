"""No accelerator, model checkpoints, real benchmark contents or execution of generated code."""

from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import switch_cycle_quality_cases as fx

with patch.object(sys, "path", [fx.SCRIPTS, *sys.path]):
    import switch_ascend_public_quality as public

digest = public.digest


class Public(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = fx.ThreeArms
        source.setUpClass()
        cls.addClassCleanup(source.doClassCleanups)
        cls.plan, cls.obs = source.plan, source.obs
        cls.paths = {k: v for k, v in source.request["paths"].items() if k != "business"}

    def setUp(self):
        self.req = public.prepare(
            self.paths,
            environment_sha256=digest("one image"),
            template_sha256=digest("shared template"),
        )
        self.pin = public.freeze(self.plan, self.obs, self.req)
        self.req["contract_sha256"] = digest(self.pin)

    def test_existing_sync_collector_only_generates_available_questions(self):
        provider = fx.Fixture(self.obs)
        originals = []

        @contextmanager
        def factory(*args):
            with provider.activate(*args) as (active, _):
                engine = fx.Sync()
                yield active, engine, engine.sampling, engine, [2]

        def audit(raw):
            originals.append(deepcopy(raw))
            return digest(raw)

        activated = fx.cycle.bind(factory, audit=audit, timeout_s=2)
        report = public.collect(self.plan, self.obs, self.req, activate=activated, authorize=digest)
        self.assertEqual(len(originals), 18)
        self.assertEqual(
            [r["dataset"] for r in originals], list(("gsm8k",) * 3 + ("longbenchv2",) * 3) * 3
        )
        self.assertEqual(len(provider.closed), 3)
        quality = report["quality"]
        self.assertTrue(quality["business_pending"])
        self.assertFalse(
            quality["passed"] or quality["public_quality_pass"] or quality["deployment_permitted"]
        )
        self.assertEqual(set(quality["datasets"]), set(self.paths))
        self.assertEqual(set(quality["pending"]), {"mmlu", "humaneval"})
        self.assertEqual(quality["public_status"], "pending")
        with self.assertRaises((ValueError, KeyError)):
            public.large.assess(self.plan, self.obs, report["evidence"])

    def test_missing_pin_wrong_generation_and_denial_block_collection(self):
        def run(req, approve=digest):
            return public.collect(self.plan, self.obs, req, activate=self.fail, authorize=approve)

        req = deepcopy(self.req)
        del req["contract_sha256"]
        self.assertEqual(run(req)["quality"]["reason"], "missing_contract_pin")
        with self.assertRaisesRegex(ValueError, "authorization"):
            run(self.req, lambda _: True)
        changed = deepcopy(self.req)
        changed["spec"]["generation"]["seed"] = 6
        with self.assertRaisesRegex(ValueError, "sampling"):
            run(changed)
        changed = deepcopy(self.req)
        changed["spec"]["template_sha256"] = digest("different template")
        with self.assertRaisesRegex(ValueError, "changed public"):
            run(changed)
        self.assertEqual(run(self.req, None)["quality"]["reason"], "missing_authorization")

    def test_nonidentical_templates_keep_cross_model_scores_separate(self):
        # A synthetic pair with distinct tokenizer bundles and no token-rate comparison.
        plan = deepcopy(self.plan)
        p = plan.pop("preflight")
        changed = digest("different source bundle")
        plan["arms"]["old_best"]["tokenizer_sha256"] = changed
        p["tokens"]["old"]["tokenizer_bundle_sha256"] = changed
        p["manifests"]["source"]["tokenizer_bundle_sha256"] = changed
        plan["preflight"] = fx.cycle.prep._build(plan, p["profiles"], p["tokens"], p["manifests"])
        obs = dict(deepcopy(self.obs), plan_sha256=digest(plan), same_tokenizer=False)
        for batch in obs["batches"]:
            for name in set(batch["ratios"]) - {"requests_per_s", "ttft_p95_ms", "e2e_p95_ms"}:
                batch["ratios"][name] = batch["pooled_margins"][name] = None
        req = deepcopy(self.req)
        pins = dict(old_best=digest("old"), new_native=digest("new"), new_optimized=digest("new"))
        req["arm_templates"] = pins
        req["spec"]["template_sha256"] = digest(pins)
        req["contract_sha256"] = digest(public.freeze(plan, obs, req))

        class Adapter(fx.Sync):
            def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces=None):
                return bytes(ids).decode()

            def apply_chat_template(self, *args, **kwargs):
                return self.prefix + super().apply_chat_template(*args, **kwargs)

        for different in (False, True):
            provider = fx.Fixture(obs)

            @contextmanager
            def factory(name, arm, binding):
                self.assertEqual(binding["template_sha256"], pins[name])
                with provider.activate(name, arm, binding) as (active, _):
                    engine = Adapter()
                    engine.prefix = "older " if different and name == "old_best" else ""
                    yield active, engine, engine.sampling, engine, [2]

            activate = fx.cycle.bind(factory, audit=digest, timeout_s=2)
            report = public.collect(plan, obs, req, activate=activate, authorize=digest)
            panel = report["quality"]
            old = panel["comparisons"]["old_best"]
            self.assertFalse(panel["public_quality_pass"] or old["same_tokenizer"])
            self.assertEqual(old["verdict"], "inconclusive")
            self.assertEqual(len(provider.closed), 3)
            for ds in self.paths:
                self.assertEqual(old["datasets"][ds]["text_input_verified"], not different)
                self.assertTrue(
                    panel["comparisons"]["new_native"]["datasets"][ds]["text_input_verified"]
                )
                if different:
                    self.assertEqual(panel["text_diagnostic"][ds], "inconclusive")
        req["arm_templates"]["old_best"] = digest("other")
        with self.assertRaisesRegex(ValueError, "arm template"):
            public.collect(plan, obs, req, activate=self.fail, authorize=self.fail)

    def test_wrong_public_answer_is_kept_as_a_regression(self):
        provider = fx.Fixture(self.obs)

        @contextmanager
        def wrong(name, *args):
            with provider.activate(name, *args) as (active, generate):

                def altered(ds, *args):
                    reply = generate(ds, *args)
                    if name == "new_optimized" and ds == "gsm8k":
                        reply["rows"][0]["response_text"] = "answer:43"
                    return reply

                yield active, altered

        report = public.collect(self.plan, self.obs, self.req, activate=wrong, authorize=digest)[
            "quality"
        ]
        self.assertEqual(report["datasets"]["gsm8k"]["verdict"], "regression")
        self.assertEqual(report["public_status"], "regression")
        self.assertFalse(report["public_quality_pass"])
        self.assertEqual(len(provider.calls), 18)

    def test_public_contract_never_uses_business_questions(self):
        with self.assertRaisesRegex(ValueError, "public request"):
            public.prepare(
                dict(self.paths, business=self.paths["gsm8k"]),
                environment_sha256=digest("one image"),
                template_sha256=digest("shared template"),
            )
        req = public.prepare(
            {}, environment_sha256=digest("one image"), template_sha256=digest("template")
        )
        self.assertEqual(
            public.collect(self.plan, self.obs, req, activate=self.fail)["quality"]["reason"],
            "missing_public_inputs",
        )
        formal = fx.cycle.collect(self.plan, self.obs, self.req, activate=self.fail)
        self.assertEqual(formal["quality"]["reason"], "missing_labels")

    def test_four_fixture_sets_grade_after_release_and_cannot_promote(self):
        source = fx.Fixture(self.obs)
        originals, grades = [], []

        class NoJudge(RuntimeError):
            pass

        class Judge:
            identity = {"fixture": True}
            reject = False

        class Originals(fx.Sync):
            def step(self):
                if next(iter(self.pending.values()))[1].max_tokens != 1:
                    return super().step()
                replies = []
                for rid, (ids, params) in list(self.pending.items()):
                    assert bytes(ids) == b"fixture prompt mmlu"
                    out = fx.wire.Record(index=0, token_ids=[65], text="A", finish_reason="length")
                    replies.append(
                        fx.wire.Record(
                            request_id=rid,
                            prompt_token_ids=ids,
                            num_cached_tokens=0,
                            outputs=[out],
                            finished=True,
                        )
                    )
                    del self.pending[rid]
                return replies

        @contextmanager
        def factory(*args):
            with source.activate(*args) as (active, _):
                engine = Originals()
                yield active, engine, engine.sampling, engine, [2]

        def audit(record):
            originals.append(deepcopy(record))
            return digest(record)

        def score(ds, rows, predictions, *, sandbox):
            self.assertEqual(len(source.closed), 3)
            self.assertEqual(len(predictions), len(rows))
            if ds == "humaneval" and sandbox.reject:
                raise NoJudge()
            grades.append(ds)
            if ds == "humaneval":
                return dict(
                    outcomes=[True],
                    judgments=[
                        dict(
                            isolation_sha256=digest(sandbox.identity),
                            status="passed",
                            evidence_sha256=digest([len(grades), "proof"]),
                            request_sha256=digest([len(grades), "request"]),
                        )
                    ],
                )
            return dict(outcomes=[True])

        extras = SimpleNamespace(
            RunscSandbox=Judge,
            TrustedJudge=Judge,
            SandboxUnavailable=NoJudge,
            dataset_sha256=lambda ds, p: digest(ds),
            load=lambda ds, p, **kw: [dict(id=ds, category="all")],
            build_case=lambda ds, row: ("fixture prompt " + ds, "ref" + ds),
            score=score,
        )
        activate = fx.cycle.bind(factory, audit=audit, timeout_s=2)
        # Exercise only glue here. The original-corpus readers and grading adapters
        # have their own tests. The fixture never evaluates a generated program.
        with (
            patch.object(public, "_extra", return_value=extras),
            patch.object(public, "script_id", side_effect=digest),
        ):
            paths = dict(self.paths, mmlu=__file__, humaneval=__file__)
            for sandbox in (Judge(), Judge(), None):
                source.closed.clear()
                originals.clear()
                if sandbox is not None and grades:
                    sandbox.reject = True
                req = public.prepare(
                    paths, environment_sha256=digest("env"), template_sha256=digest("template")
                )
                contract = public.freeze(self.plan, self.obs, req, sandbox=sandbox)
                req["contract_sha256"] = digest(contract)
                result = public.collect(
                    self.plan, self.obs, req, activate=activate, authorize=digest, sandbox=sandbox
                )
                report = result["quality"]
                self.assertEqual(len(originals), 36 if sandbox is not None else 27)
                for run in originals:
                    if run["dataset"] in ("humaneval", "mmlu"):
                        self.assertEqual(
                            bytes(run["rows"][0]["input_ids"]).decode(),
                            "fixture prompt " + run["dataset"],
                        )
                self.assertEqual(
                    set(report["datasets"]), set(public.DATASETS) - set(report["pending"])
                )
                self.assertFalse(
                    report["public_quality_pass"]
                    or report["passed"]
                    or report["deployment_permitted"]
                )
                self.assertTrue(report["business_pending"])
                if sandbox is None or sandbox.reject:
                    self.assertIn("humaneval", report["pending"])
                else:
                    self.assertFalse(report["pending"])
                    self.assertEqual(report["public_status"], "within_limits")
        self.assertEqual(grades.count("mmlu"), 27)
        self.assertEqual(grades.count("humaneval"), 9)

"""Fixture-only adapter, private synthetic labels and the real pinned scorers."""

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_rewrite_quality_cases as fx
import switch_rewrite_vllm_cases as wire

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_cycle_quality as cycle

digest = fx.digest


class Fixture:
    """Deliberately refuses all engine plans. Never connect to a real model."""

    def __init__(self, observation, fault=None):
        self.obs, self.fault = observation, fault
        self.calls, self.closed = [], []

    @contextmanager
    def activate(self, name, arm, binding):
        if binding["scope"] != "fixture" or binding["arm_sha256"] != digest(arm):
            raise AssertionError("only a matching test fixture is allowed")
        start = self.obs["released_ns"] + 1 + 100 * len(self.closed)
        active = dict(
            binding,
            fresh=True,
            released=False,
            start_ns=start,
            lease_sha256=digest([name, "quality_lease"]),
            service_sha256=digest([name, "quality_service"]),
            canary_sha256=digest([name, "quality_canary"]),
            rank_proofs=[digest([name, "quality_rank", i]) for i in range(arm["devices"])],
        )
        fault = self.fault
        if fault == "clock":
            active["start_ns"] = self.obs["released_ns"]
        if fault == "reuse":
            active["rank_proofs"][0] = self.obs["receipts"][0]
        if fault == "rank":
            active["rank_proofs"].pop()
        if fault == "scope":
            active["scope"] = "cpu_diagnostic"

        def generate(ds, n, prompts, generation):
            self.calls.append((name, ds, n))
            if "private-label" in str((prompts, arm, binding, generation)):
                raise AssertionError("reference leaked")
            answer = dict(
                gsm8k="answer:42", longbenchv2="The correct answer is (A)", business="private-label"
            )[ds]
            rows = [
                dict(
                    ok=True,
                    prompt_sha256=cycle.quality.text_pin(p),
                    response_text=answer,
                    input_ids=list(p.encode()),
                    output_tokens=3,
                    finish_reason="stop",
                )
                for p in prompts
            ]
            if fault == "timeout":
                raise TimeoutError("fixture")
            if fault == "fail":
                rows[0]["ok"] = False
            if fault == "settings":
                generation["concurrency"] = 1
            if fault == "activation":
                active["template_sha256"] = digest("different template")
            if fault == "length":
                rows[0]["finish_reason"] = "length"
            if fault == "order":
                rows.reverse()
            if fault == "ids" and name == "new_optimized":
                rows[0]["input_ids"][0] ^= 1
            if ds == "business" and name == "new_optimized":
                if fault == "regression":
                    rows[0]["response_text"] = "not equal"
                if fault == "truncated":
                    rows[0].update(
                        output_tokens=generation["max_output_tokens"], finish_reason="length"
                    )
            return dict(run_sha256=digest([name, ds, 1 if fault == "round" else n]), rows=rows)

        try:
            yield active, generate
        finally:
            self.closed.append(name)
            active.update(
                end_ns=start + 50,
                released=fault != "release",
                release_sha256=digest([name, "quality_release"]),
            )


class Sync(wire.LocalEngine):
    """Cumulative synchronous API for the fixture only, with a byte-level tokenizer."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        assert (
            len(messages) == 1
            and messages[0]["role"] == "user"
            and "private-label" not in str(messages)
        )
        return "user " + messages[0]["content"] + " assistant"

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return list(text.encode())

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is True
        return bytes(ids).decode()

    @staticmethod
    def sampling(**kwargs):
        kwargs.setdefault("stop", [])
        return wire.Record(output_kind="CUMULATIVE", **kwargs)

    def step(self):
        if self.fault == "timeout":
            self.clock = 10**12
            return []
        if not next(iter(self.pending.values()))[1].stop:
            return super().step()
        result = []
        for rid, (ids, params) in list(self.pending.items()):
            assert params.stop == ["Question"]
            out = wire.Record(
                index=0,
                text="answer:42",
                token_ids=list(b"answer:42Question"),
                finish_reason="stop",
                stop_reason="Question",
            )
            if self.fault == "bad_stop":
                out.token_ids = out.token_ids[:-1]
            result.append(
                wire.Record(
                    request_id=rid,
                    prompt_token_ids=ids,
                    num_cached_tokens=0,
                    finished=True,
                    outputs=[out],
                )
            )
            del self.pending[rid]
        return result

    def add_request(self, rid, prompt, params):
        if not self.pending:
            self.steps = 0
        super().add_request(rid, prompt, params)


class ThreeArms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = patch.object(sys, "path", [SCRIPTS, *sys.path])
        env.start()
        cls.addClassCleanup(env.stop)
        t = tempfile.TemporaryDirectory()
        cls.addClassCleanup(t.cleanup)
        root = Path(t.name)
        cls.plan, receipts, ledger = fx.fx.build(root, regression=False)
        _, cls.obs = fx.fx.history.observe(
            cls.plan,
            *receipts[2:],
            prior=receipts[0],
            prior_coverage=receipts[1],
            accounting=ledger,
        )
        spec, paths = fx.inputs(root)
        cls.request = dict(spec=spec, paths=paths)
        contract = cycle.freeze(cls.plan, cls.obs, cls.request)
        cls.request["contract_sha256"] = digest(contract)

    def collect(self, engine, request=None):
        return cycle.collect(
            self.plan,
            self.obs,
            self.request if request is None else request,
            activate=engine.activate,
        )

    def test_synchronous_adapter_keeps_private_token_originals_and_audits_every_run(self):
        source = Fixture(self.obs)
        originals = {}

        @contextmanager
        def launch(*args):
            with source.activate(*args) as (active, _):
                engine = Sync()
                yield active, engine, engine.sampling, engine, [2]

        def save(raw):
            key = digest(raw)
            originals[key] = raw
            return key

        activate = cycle.bind(launch, audit=save, timeout_s=60)
        result = cycle.collect(self.plan, self.obs, self.request, activate=activate)
        self.assertEqual(len(originals), 27)
        self.assertEqual(result["quality"]["status"], "diagnostic_only")
        for arm in result["evidence"]["execution"]["arms"].values():
            for ds, runs in arm["datasets"].items():
                for run in runs:
                    saved = originals[run["run_sha256"]]
                    expected = list(b"answer:42Question") if ds == "gsm8k" else [43, 2]
                    self.assertEqual(saved["output_ids"][0], expected)
                    row = run["rows"][0]
                    self.assertEqual(row["input_tokens"], len(saved["rows"][0]["input_ids"]))
                    self.assertEqual(row["response_text"], "answer:42" if ds == "gsm8k" else "+")
                    self.assertEqual(row["output_tokens"], len(expected))
                    self.assertEqual(row["correct"], ds == "gsm8k")

    def test_adapter_aborts_unfinished_runs_and_rejects_bad_stop_or_private_sink(self):
        for fault in ("timeout", "bad_stop", "missing_audit"):
            engine = Sync(fault)
            engine.clock = 100
            source = Fixture(self.obs)

            @contextmanager
            def launch(*args):
                with source.activate(*args) as (active, _):
                    yield active, engine, engine.sampling, engine, [2]

            activate = cycle.bind(launch, audit=lambda _: None, timeout_s=1)
            error = TimeoutError if fault == "timeout" else ValueError
            reason = {"timeout": "deadline", "bad_stop": "stop", "missing_audit": "original"}[fault]
            with patch.object(cycle.time, "perf_counter_ns", side_effect=lambda: engine.clock):
                with self.assertRaisesRegex(error, reason):
                    cycle.collect(self.plan, self.obs, self.request, activate=activate)
            self.assertEqual(source.closed, ["new_native"])
            self.assertFalse(engine.pending)
            self.assertEqual(bool(engine.aborted), fault == "timeout")

    def test_collection_generates_three_rounds_per_dataset_and_arm_then_replays(self):
        engine = Fixture(self.obs)
        result = self.collect(engine)
        self.assertEqual(engine.closed, list(cycle.large.ARMS))
        self.assertEqual(
            engine.calls,
            [
                (a, d, n)
                for a in cycle.large.ARMS
                for d in cycle.quality.DATASETS
                for n in range(1, 4)
            ],
        )
        report = result["quality"]
        self.assertEqual(report["status"], "diagnostic_only")
        self.assertFalse(
            any(
                report[k]
                for k in (
                    "veto",
                    "passed",
                    "deployment_permitted",
                    "service_evidence",
                    "quality_evidence",
                )
            )
        )
        for panel in report["comparisons"].values():
            self.assertEqual(panel["verdict"], "within_limits")
        self.assertNotIn("private-label", json.dumps(report))
        self.assertNotIn(str(self.request["paths"]["business"]), json.dumps(report))
        evidence = json.loads(json.dumps(result["evidence"]))
        self.assertEqual(cycle.large.assess(self.plan, self.obs, evidence), report)
        row = evidence["execution"]["arms"]["new_native"]["datasets"]["gsm8k"][0]["rows"][0]
        self.assertTrue(row["correct"])
        row["response_text"] = "tampered"
        with self.assertRaises(ValueError):
            cycle.large.assess(self.plan, self.obs, evidence)

    def test_regression_and_length_are_independent_paired_failures(self):
        for fault, axis in (("regression", "accuracy"), ("truncated", "truncation")):
            report = self.collect(Fixture(self.obs, fault))["quality"]
            for panel in report["comparisons"].values():
                category = panel["datasets"]["business"]["categories"][digest("sensitive")]
                self.assertEqual(category[axis]["verdict"], "regression")
                self.assertEqual(panel["verdict"], "regression")
            self.assertFalse(report["veto"] or report["passed"])

    def test_missing_data_or_different_pin_never_starts_an_engine(self):
        engine = Fixture(self.obs)
        request = deepcopy(self.request)
        for bad, reason in (
            (None, "missing_labels"),
            (dict(request, paths={}), "missing_labels"),
            (dict(request, contract_sha256=None), "missing_contract_pin"),
        ):
            result = cycle.collect(self.plan, self.obs, bad, activate=engine.activate)
            self.assertEqual(result["quality"]["reason"], reason)
            self.assertIsNone(result["evidence"])
        self.assertEqual(
            cycle.collect(self.plan, self.obs, request)["quality"]["reason"], "missing_engine"
        )
        with self.assertRaisesRegex(ValueError, "frozen"):
            self.collect(engine, dict(request, contract_sha256=digest("wrong")))
        with self.assertRaises(ValueError):
            cycle.freeze(dict(self.plan, scope="cpu_diagnostic"), self.obs, request)
        self.assertFalse(engine.calls or engine.closed)

    def test_no_retry_or_unreleased_service_on_drift(self):
        for fault in (
            "settings",
            "activation",
            "clock",
            "scope",
            "reuse",
            "rank",
            "ids",
            "release",
            "round",
            "order",
            "fail",
            "length",
            "timeout",
        ):
            with self.subTest(fault=fault):
                engine = Fixture(self.obs, fault)
                with self.assertRaises((ValueError, TimeoutError)):
                    self.collect(engine)
                self.assertEqual(
                    engine.closed,
                    ["new_native", "new_optimized"] if fault == "ids" else ["new_native"],
                )
                self.assertEqual(len(engine.calls), len(set(engine.calls)))
                if fault in ("clock", "scope", "reuse", "rank"):
                    self.assertFalse(engine.calls)

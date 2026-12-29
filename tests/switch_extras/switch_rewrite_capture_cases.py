"""Local callback protocol tests. Byte computations and timings are never model evidence."""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

import switch_rewrite_metrics_cases as samples

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_rewrite_capture as collector
    from switch_trial import digest


def _sample():
    plan = samples.sample_plan(scope="cpu_diagnostic")
    texts = {
        key: f"<|im_start|>user\n改写私有输入 {i}  \r\n<|im_end|>\n<|im_start|>assistant\n"
        for i, key in enumerate(plan["prompts"])
    }
    plan.update(
        temperature=0,
        seed=0,
        ignore_eos=False,
        prompts={k: hashlib.sha256(t.encode()).hexdigest() for k, t in texts.items()},
    )
    return plan, texts


def _byte_stream(texts, options, deadline_ns):
    """CPU-only deterministic toy: work on each byte string, interleave output slots."""
    data = [t.encode("utf-8") for t in texts]
    states = [hashlib.sha256(raw) for raw in data]
    output = min(3, options["max_tokens"])
    for step in range(output):
        for index, state in enumerate(states):
            if time.perf_counter_ns() >= deadline_ns:
                raise TimeoutError
            yield dict(index=index, token_id=65 + state.digest()[step] % 26)
    for index in reversed(range(len(data))):
        yield dict(
            index=index,
            prompt_sha256=states[index].hexdigest(),
            input_tokens=len(data[index]),
            finish="stop" if output < options["max_tokens"] else "length",
            empty=False,
            cached_tokens=0,
        )


@contextmanager
def cpu_activate(name, arm_spec, sample_sha256):
    """Inject explicitly into a cpu_diagnostic fixture only. No plugin or model loading."""
    proof = dict(
        arm_sha256=digest(arm_spec),
        sample_sha256=sample_sha256,
        activation_sha256=digest(["test-only", name, sample_sha256, arm_spec]),
        quiescent=True,
        released=False,
        peak_bytes=None,
        prefix_cache=False,
        apply_chat_template=False,
        add_special_tokens=False,
    )
    try:
        yield proof, _byte_stream
    finally:
        proof["released"] = True


class FixedBatches(unittest.TestCase):
    def setUp(self):
        self.plan, self.texts = _sample()

    def test_cpu_arms_share_exact_batches_and_one_clock(self):
        calls, active, exits = [], [], []
        initial = deepcopy((self.plan, self.texts))

        @contextmanager
        def watch(name, spec, sid):
            self.assertEqual(len(active), len(exits))
            active.append((name, sid))
            with cpu_activate(name, spec, sid) as (proof, generate):

                def batch(texts, options, deadline):
                    self.assertIs(type(texts), tuple)
                    self.assertEqual(
                        options,
                        dict(
                            max_tokens=self.plan["max_tokens"],
                            temperature=0,
                            seed=0,
                            ignore_eos=False,
                        ),
                    )
                    calls.append((name, texts))
                    yield from generate(texts, options, deadline)

                yield proof, batch
            exits.append((name, sid))

        start = time.perf_counter_ns()
        receipt = collector.capture(self.plan, self.texts, watch)
        end = time.perf_counter_ns()
        collector.metrics.verify(self.plan, receipt)
        self.assertEqual(initial, (self.plan, self.texts))
        self.assertEqual(active, exits)
        rounds = self.plan["warmups"] + self.plan["repeats"]
        self.assertEqual(len({sid for name, sid in active}), 8 * rounds)
        self.assertEqual([x["batch"] for x in receipt["batches"]], [1, 5, 8, 16])
        self.assertNotIn("<|im_start|>", json.dumps(receipt))
        expected = []
        for cell, observed in zip(self.plan["batches"], receipt["batches"]):
            self.assertEqual(len(observed["rounds"]), rounds)
            for i, pair in enumerate(observed["rounds"]):
                arms = ["new_native", "new_optimized"]
                self.assertEqual([a["name"] for a in pair], arms if i % 2 == 0 else arms[::-1])
                for arm in pair:
                    self.assertTrue(arm["released"] and arm["quiescent"])
                    self.assertIsNone(arm["peak_bytes"])
                    for keys, group in zip(cell["groups"], arm["groups"]):
                        expected.append((arm["name"], tuple(self.texts[k] for k in keys)))
                        self.assertGreaterEqual(group["start_ns"], start)
                        rows = group["requests"]
                        self.assertEqual([r["request_sha256"] for r in rows], keys)
                        for k, row in zip(keys, rows):
                            self.assertEqual(row["input_tokens"], len(self.texts[k].encode()))
                            self.assertLess(group["start_ns"], row["first_ns"])
                            self.assertLess(row["first_ns"], row["last_ns"])
                            self.assertLessEqual(row["last_ns"], row["end_ns"])
                            self.assertNotIn("token_id", row)
                        start = max(r["end_ns"] for r in rows)
        self.assertLessEqual(start, end)
        self.assertEqual(calls, expected)

    def test_coverage_is_separate_and_includes_exact_padding(self):
        receipt = collector.capture(self.plan, self.texts, cpu_activate, section="coverage")
        self.assertEqual(receipt["section"], "coverage")
        for cell, measured in zip(self.plan["coverage"], receipt["batches"]):
            for pair in measured["rounds"]:
                for arm in pair:
                    actual = [[r["request_sha256"] for r in g["requests"]] for g in arm["groups"]]
                    self.assertEqual(actual, cell["groups"])

    def test_paired_incumbent_replays_the_complete_fixture_gate(self):
        # An illustrative prior supplies deterministic gate timings, never measured gains.
        plan = dict(self.plan, scope="fixture")
        prior = samples.receipt_for(plan)
        for batch in prior["batches"]:
            for pair in batch["rounds"]:
                for arm in pair:
                    for group in arm["groups"]:
                        # The synthetic prior must predate this process's monotonic clock.
                        group["start_ns"] //= 100_000
                        for row in group["requests"]:
                            for field in ("first_ns", "last_ns", "end_ns"):
                                row[field] //= 100_000
                            raw = self.texts[row["request_sha256"]].encode()
                            tokens = [65 + b % 26 for b in hashlib.sha256(raw).digest()[:3]]
                            row.update(answer_sha256=digest(tokens), input_tokens=len(raw))
        self.assertTrue(collector.metrics.verify(plan, prior)["front_gate"])

        @contextmanager
        def fixture(name, spec, sid):
            with cpu_activate(name, spec, sid) as (proof, generate):
                yield proof, generate
            proof["peak_bytes"] = [4096] * spec["devices"]

        receipt = collector.capture(plan, self.texts, fixture, prior=prior)
        self.assertEqual(receipt["control"], "old_best")
        self.assertEqual(receipt["prior_sha256"], digest(prior))
        result = collector.metrics.verify(plan, receipt, prior=prior)
        self.assertTrue(result["output_consistent"])
        self.assertFalse(result["service_evidence"])

    def test_invalid_prior_or_raw_prompt_never_activates(self):
        calls = []

        def unexpected(*args):
            calls.append(args)

        key = next(iter(self.texts))
        for texts, kwargs in (
            (dict(self.texts, **{key: self.texts[key].strip()}), {}),
            ({}, {}),
            (self.texts, dict(prior={})),
            (self.texts, dict(prior=samples.receipt_for(self.plan))),
            (self.texts, dict(section="coverage", prior={})),
            (self.texts, dict(timeout_s=0)),
        ):
            with self.assertRaises((ValueError, KeyError)):
                collector.capture(self.plan, texts, unexpected, **kwargs)
        for options in (dict(temperature=0.5), dict(seed=False), dict(ignore_eos=True)):
            with self.assertRaises(ValueError):
                collector.capture(dict(self.plan, **options), self.texts, unexpected)
        self.assertFalse(calls)

    def test_partial_and_single_token_endings_keep_real_timestamps(self):
        keys = list(self.texts)[:3]
        texts = tuple(self.texts[k] for k in keys)
        settings = {k: self.plan[k] for k in collector._OPTIONS}

        def partial(raw, options, deadline):
            yield dict(index=2, token_id=3)
            for i, finish in enumerate(("prefill", "error", "stop")):
                yield dict(
                    index=i,
                    prompt_sha256=self.plan["prompts"][keys[i]],
                    input_tokens=len(raw[i]),
                    finish=finish,
                    empty=i < 2,
                    cached_tokens=0,
                )

        group = collector._group(partial, texts, keys, self.plan["prompts"], settings, 10**9)
        prefill, error, single = group["requests"]
        for r in (prefill, error):
            self.assertEqual((r["tokens"], r["first_ns"], r["last_ns"]), (0, None, None))
            self.assertEqual(r["answer_sha256"], digest([]))
        self.assertEqual(single["first_ns"], single["last_ns"])
        self.assertEqual(single["answer_sha256"], digest([3]))

    def test_bad_streams_and_proofs_abort_and_always_release(self):
        for fault in (
            "cache",
            "template",
            "special",
            "busy",
            "wrong_arm",
            "stale",
            "missing",
            "clock",
            "drift",
            "leak",
            "timeout",
            "closed",
            "extra",
            "overrun",
            "wrong_prompt",
            "suppressed",
            "token_type",
            "not_released",
            "changed",
            "buffered",
            "peak",
        ):
            opened, closed = [], []

            @contextmanager
            def activate(name, spec, sid):
                opened.append(sid)
                with cpu_activate(name, spec, sid) as (proof, generate):
                    proof.update(
                        {
                            "cache": dict(prefix_cache=True),
                            "template": dict(apply_chat_template=True),
                            "special": dict(add_special_tokens=True),
                            "busy": dict(quiescent=False),
                            "wrong_arm": dict(arm_sha256=digest("wrong")),
                            "stale": dict(activation_sha256=digest("reused")),
                        }.get(fault, {})
                    )

                    def altered(texts, options, deadline):
                        if fault == "leak":
                            raise RuntimeError(texts[0])
                        if fault == "closed":
                            proof["released"] = True
                        if fault == "changed":
                            options["seed"] += 1
                        if fault == "overrun":
                            for _ in range(options["max_tokens"] + 1):
                                yield dict(index=0, token_id=1)
                        for event in generate(texts, options, deadline):
                            if "token_id" in event and fault == "token_type":
                                event["token_id"] = True
                            if "finish" in event:
                                if fault in ("missing", "suppressed"):
                                    continue
                                if fault == "wrong_prompt":
                                    event["prompt_sha256"] = digest("different")
                                if fault == "clock":
                                    event["first_ns"] = 1
                                if fault == "drift":
                                    event["cached_tokens"] = 1
                            yield event
                        if fault == "extra":
                            yield dict(index=0, token_id=5)

                    try:
                        yield (
                            proof,
                            (lambda *a: list(altered(*a))) if fault == "buffered" else altered,
                        )
                    except ValueError:
                        if fault != "suppressed":
                            raise
                    finally:
                        closed.append(sid)
                if fault == "not_released":
                    proof["released"] = False
                if fault == "peak":
                    proof["peak_bytes"] = [999]

            with self.subTest(fault=fault), self.assertRaises(ValueError) as err:
                collector.capture(
                    self.plan,
                    self.texts,
                    activate,
                    section="coverage",
                    timeout_s=1e-9 if fault == "timeout" else 60,
                )
            self.assertTrue(opened)
            self.assertEqual(opened, closed)
            self.assertNotIn("<|im_start|>", str(err.exception))

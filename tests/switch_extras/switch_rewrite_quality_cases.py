"""Offline replay of labelled miniature sets. No engine, service or device is used."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_rewrite_history_cases as fx

with patch.object(sys, "path", [str(fx.paid.ROOT / "scripts"), *sys.path]):
    import switch_rewrite_quality as quality

digest, budget = fx.digest, fx.budget


def inputs(root):
    data = {
        "gsm8k": [dict(question="6 times 7", answer="#### 42")],
        "longbenchv2": [
            dict(
                _id=level,
                difficulty=level,
                question="Choose the first",
                context="a test",
                choice_A="first",
                choice_B="second",
                choice_C="third",
                choice_D="fourth",
                answer="A",
                length="long",
            )
            for level in ("hard", "easy")
        ],
        "business": [
            dict(id=i, category=c, question="test-" + c, answer="private-label")
            for i, c in enumerate(("sensitive", "regular"))
        ],
    }
    spec = dict(
        environment_sha256=digest("one image"),
        template_sha256=digest("shared template"),
        generation=quality.generation(),
        datasets={},
    )
    paths = {}
    gate = dict(accuracy_bp=0, truncation_bp=0)
    for name, categories in (
        ("gsm8k", ["all"]),
        ("longbenchv2", ["long"]),
        ("business", ["sensitive", "regular"]),
    ):
        rows = data[name]
        text = (
            json.dumps(rows)
            if name == "longbenchv2"
            else "".join(json.dumps(r) + "\n" for r in rows)
        )
        path = paths[name] = root / (name + ".data")
        path.write_bytes(text.encode())
        spec["datasets"][name] = dict(
            dataset_sha256=quality.text_pin(text),
            count=len(rows),
            gates=dict(overall=gate, categories={c: gate for c in categories}),
        )
        if name == "longbenchv2":
            spec["datasets"][name]["gates"]["difficulty"] = {"hard": gate, "easy": gate}
    return spec, paths


def execution(plan, obs, contract):
    result = dict(contract_sha256=digest(contract), evaluated_on="2025-01-03", arms={})
    spec = contract["spec"]
    for index, name in enumerate(quality.ARMS):
        start = obs["released_ns"] + 1 + 200 * index
        arm = contract["arms"][name]
        service = result["arms"][name] = dict(
            arm_sha256=arm["arm_sha256"],
            settings_sha256=arm["settings_sha256"],
            environment_sha256=spec["environment_sha256"],
            template_sha256=spec["template_sha256"],
            generation=spec["generation"].copy(),
            clock_sha256=obs["clock_sha256"],
            start_ns=start,
            end_ns=start + 100,
            service_sha256=digest(["service", name]),
            lease_sha256=digest(["lease", name]),
            release_sha256=digest(["release", name]),
            rank_proofs=[digest(["rank", name, r]) for r in range(plan["arms"][name]["devices"])],
            canary_sha256=digest(["canary", name]),
            datasets={},
        )
        for ds, samples in contract["samples"].items():
            runs = service["datasets"][ds] = []
            for rep in range(1, 4):
                rows = []
                for sample in samples:
                    answer = (
                        "private-label"
                        if sample["category"] == ("regular" if index else "sensitive")
                        else "miss"
                    )
                    body, pred, correct = {
                        "gsm8k": ("answer:42", "42", True),
                        "longbenchv2": ("The correct answer is (A)", "A", True),
                        "business": (answer, answer, answer == "private-label"),
                    }[ds]
                    rows.append(
                        dict(
                            id=sample["id"],
                            prompt_sha256=sample["prompt_sha256"],
                            reference_sha256=sample["reference_sha256"],
                            ok=True,
                            response_text=body,
                            response_sha256=quality.text_pin(body),
                            prediction_sha256=quality.text_pin(pred),
                            correct=correct,
                            input_tokens=20,
                            output_tokens=4,
                            finish_reason="stop",
                        )
                    )
                runs.append(
                    dict(
                        round=rep,
                        run_sha256=digest([name, ds, rep]),
                        raw_sha256=digest(rows),
                        rows=rows,
                    )
                )
    return result


def reviewed(obs, proof, when="2025-01-04"):
    item = fx.signed(obs, rejection=digest(proof))
    item["quality"] = proof
    item["review"].update(observed_on="2025-01-02", reviewed_on=when)
    item["review_sha256"] = digest(item["review"])
    return item


class QualityReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.plan, chain, bill = fx.build(cls.root, regression=False)
        _, cls.record = fx.history.observe(
            cls.plan, *chain[2:], prior=chain[0], prior_coverage=chain[1], accounting=bill
        )
        cls.activation = chain[0]["batches"][0]["rounds"][0][0]["activation_sha256"]
        cls.spec, cls.paths = inputs(cls.root)
        cls.contract = quality.freeze(cls.plan, cls.record, cls.spec, cls.paths)
        cls.raw = execution(cls.plan, cls.record, cls.contract)
        cls.proof = quality.replay(
            cls.plan, cls.record, cls.contract, digest(cls.contract), cls.paths, cls.raw
        )
        cls.entries = [fx.priced(cls.plan), fx.priced(fx.variant(cls.plan, chunk=3072))]

    def rescore(self, raw):
        return quality.replay(
            self.plan, self.record, self.contract, digest(self.contract), self.paths, raw
        )

    def test_quality_only_veto_changes_the_next_draw_after_review(self):
        self.assertEqual(fx.history._regressions(self.record), [])
        verdict = self.proof["summary"]
        self.assertEqual(verdict["verdict"], "regression")
        self.assertFalse(
            verdict["service_evidence"]
            or verdict["quality_evidence"]
            or verdict["deployment_permitted"]
        )
        self.assertEqual(
            verdict["datasets"]["business"]["reasons"], ["categories.sensitive.accuracy.regression"]
        )
        self.assertNotIn("private-label", json.dumps(self.proof))
        entry = reviewed(self.record, self.proof)
        with self.assertRaisesRegex(ValueError, "replayed independent"):
            budget.book(
                self.entries, reviews=[fx.signed(self.record, rejection=digest(self.proof))]
            )
        base = budget.book(self.entries)
        hidden = budget.book(self.entries, reviews=[entry], before="2025-01-04")
        self.assertEqual(digest(base), digest(hidden))
        current = budget.book(self.entries, reviews=[entry], before="2025-01-05")
        self.assertEqual(
            current["recall"]["records"][0]["quality_failures"],
            {"business": ["categories.sensitive.accuracy.regression"]},
        )
        # Use the same candidate enumeration and real temperature-free ranking path.
        test = fx.RewriteHistory()
        test.plan = self.plan
        test.setUp()
        self.addCleanup(test.doCleanups)
        for book, width, day in [(hidden, 2048, "2025-01-04"), (current, 3072, "2025-01-05")]:
            result = test.replay(book, before=day)
            step = result["decision"]
            self.assertEqual(step["request"]["treatment"]["prefill_chunk"], width)
            self.assertEqual(step["screen_budget"]["spent_ns"], 0)
            self.assertFalse(result["observations"])

    def test_quality_veto_releases_after_both_services_before_another_candidate(self):
        import switch_screen_prefix_cases as funding

        day = "2025-01-05"
        entry = reviewed(self.record, self.proof)
        book = budget.book(self.entries, reviews=[entry], before=day)
        source = funding.allocation(book)
        test = fx.RewriteHistory()
        test.plan = self.plan
        test.setUp()
        self.addCleanup(test.doCleanups)
        test.f.case[funding.prefix.PIN] = digest(source["header"])

        def replay(data):
            return test.replay(
                book, before=day, screen_allocation=data, screen_allocation_sha256=digest(data)
            )["decision"]["request"]

        req = replay(source)
        self.assertEqual(req["treatment"]["prefill_chunk"], 3072)
        arms = self.proof["execution"]["arms"]
        end = max(row["end_ns"] for row in arms.values())
        self.assertGreater(end, self.record["released_ns"])
        for start in (self.record["released_ns"], end - 1):
            with self.assertRaisesRegex(ValueError, "interruption"):
                replay(dict(source, screen_failures=[funding.interrupt(req, start, 4)]))
        retry = replay(dict(source, screen_failures=[funding.interrupt(req, end, 4)]))
        self.assertEqual(retry["step"], 0)

    def test_no_veto_on_tie_or_inconclusive_or_changed_statistics(self):
        raw = deepcopy(self.raw)
        runs = raw["arms"]["new_optimized"]["datasets"]["business"]
        for run, base in zip(runs, raw["arms"]["new_native"]["datasets"]["business"]):
            run.update(rows=base["rows"], raw_sha256=base["raw_sha256"])
        proof = self.rescore(raw)
        self.assertEqual(proof["summary"]["verdict"], "within_limits")
        with self.assertRaisesRegex(ValueError, "no verified"):
            budget.book(self.entries, reviews=[reviewed(self.record, proof)])
        bad = deepcopy(self.proof)
        bad["summary"]["datasets"]["business"]["reasons"] = []
        with self.assertRaisesRegex(ValueError, "no verified"):
            budget.book(self.entries, reviews=[reviewed(self.record, bad)])
        with self.assertRaisesRegex(ValueError, "outside observation"):
            budget.book(self.entries, reviews=[reviewed(self.record, self.proof, "2025-01-02")])

    def test_one_raw_detail_cannot_have_two_scores(self):
        proof = deepcopy(self.proof)
        arms = proof["execution"]["arms"]
        first, second = [arms[name]["datasets"]["business"] for name in quality.ARMS]
        for base, changed in zip(first, second):
            changed["raw_sha256"] = base["raw_sha256"]
        with self.assertRaisesRegex(ValueError, "conflicting scores"):
            budget.book(self.entries, reviews=[reviewed(self.record, proof)])

    def test_longbench_same_length_tied_but_hard_cases_lost(self):
        raw = deepcopy(self.raw)
        for index, name in enumerate(quality.ARMS):
            for run in raw["arms"][name]["datasets"]["longbenchv2"]:
                row = run["rows"][1 - index]
                text = "The correct answer is (B)"
                row.update(
                    response_text=text,
                    response_sha256=quality.text_pin(text),
                    prediction_sha256=quality.text_pin("B"),
                    correct=False,
                )
                run["raw_sha256"] = digest(run["rows"])
        proof = self.rescore(raw)
        report = proof["summary"]["datasets"]["longbenchv2"]
        self.assertEqual(report["categories"]["long"]["accuracy"]["verdict"], "within_limits")
        self.assertEqual(report["reasons"], ["difficulty.hard.accuracy.regression"])
        self.assertEqual(report["verdict"], "regression")
        self.assertIn(
            "longbenchv2",
            budget.book(self.entries, reviews=[reviewed(self.record, proof)])["recall"]["records"][
                0
            ]["quality_failures"],
        )

    def test_hypic_stop_condition_frozen(self):
        raw = deepcopy(self.raw)
        generation = deepcopy(raw["arms"]["new_optimized"]["generation"])
        self.assertEqual(generation["stop"]["gsm8k"], ["Question"])
        generation["stop"]["gsm8k"] = []
        raw["arms"]["new_optimized"]["generation"] = generation
        with self.assertRaisesRegex(ValueError, "generation"):
            self.rescore(raw)

    def test_scoring_details_not_trusted_even_with_new_detail_hash(self):
        for ds, field, value in (
            ("gsm8k", "correct", False),
            ("longbenchv2", "prediction_sha256", digest("forged")),
            ("business", "response_sha256", digest("forged")),
            ("gsm8k", "id", digest("other")),
            ("gsm8k", "input_tokens", 21),
            ("business", "finish_reason", "length"),
            ("business", "ok", False),
            ("longbenchv2", "prompt_sha256", digest("different template")),
        ):
            with self.subTest(ds=ds, field=field):
                raw = deepcopy(self.raw)
                run = raw["arms"]["new_optimized"]["datasets"][ds][1]
                run["rows"][0][field] = value
                run["raw_sha256"] = digest(run["rows"])
                with self.assertRaises(ValueError):
                    self.rescore(raw)

    def test_full_scope_fresh_lifetimes_and_activation(self):
        for key, value in (
            ("arm_sha256", digest("another model")),
            ("settings_sha256", digest("different DP")),
            ("template_sha256", digest("different template")),
            ("environment_sha256", digest("another image")),
            ("clock_sha256", digest("different clock")),
            ("start_ns", self.record["released_ns"]),
            ("rank_proofs", [digest("partial")]),
            ("canary_sha256", self.activation),
            ("generation", quality.generation(True)),
            ("service_sha256", self.raw["arms"]["new_native"]["service_sha256"]),
        ):
            with self.subTest(key=key):
                raw = deepcopy(self.raw)
                raw["arms"]["new_optimized"][key] = value
                with self.assertRaises(ValueError):
                    self.rescore(raw)
        for mutation in ("omit", "duplicate"):
            raw = deepcopy(self.raw)
            runs = raw["arms"]["new_native"]["datasets"]["longbenchv2"]
            if mutation == "omit":
                runs.pop()
            else:
                runs[-1]["run_sha256"] = runs[0]["run_sha256"]
            with self.assertRaises(ValueError):
                self.rescore(raw)

    def test_wrong_dataset_scorer_or_plan_refused(self):
        with self.assertRaisesRegex(ValueError, "quality dataset changed"):
            quality.freeze(
                self.plan, self.record, self.spec, dict(self.paths, gsm8k=self.paths["business"])
            )
        spec = deepcopy(self.spec)
        spec["datasets"]["business"]["dataset_sha256"] = fx.paid.q.SHA256
        with self.assertRaisesRegex(ValueError, "labelled"):
            quality.freeze(self.plan, self.record, spec, self.paths)
        with self.assertRaisesRegex(ValueError, "same checked"):
            quality.freeze(self.entries[1]["plan"], self.record, self.spec, self.paths)
        wrong = deepcopy(self.proof)
        wrong["contract"]["scripts"]["hypic"] = digest("different")
        with self.assertRaisesRegex(ValueError, "scorer changed"):
            budget.book(self.entries, reviews=[reviewed(self.record, wrong)])
        different = budget.book(self.entries[1:], reviews=[reviewed(self.record, self.proof)])
        self.assertEqual(different["recall"]["records"][0]["status"], "different_plan")
        self.assertFalse(different["recall"]["held"])
        with self.assertRaisesRegex(ValueError, "previous fixed-batch"):
            fx.history.PriorExecutions(
                budget.book(self.entries, reviews=[reviewed(self.record, self.proof)])
            ).check([self.raw["arms"]["new_optimized"]["rank_proofs"][0]])

    def test_private_cli_outputs_and_time_filtered_import(self):
        def put(name, obj):
            path = self.root / name
            path.write_text(json.dumps(obj), encoding="utf-8")
            return str(path)

        def run(*args):
            with redirect_stdout(StringIO()) as out:
                fx.paid.joint.main(["rewrite", *args])
            self.assertNotIn("private-label", out.getvalue())
            return json.loads(out.getvalue())

        data = [v for name, path in self.paths.items() for v in ("--dataset", name, str(path))]
        inputs = [put("checked", self.plan), put("obs", self.record)]
        contract = str(self.root / "contract")
        out = run("quality-freeze", *inputs, put("spec", self.spec), *data, "--out", contract)
        proof = str(self.root / "proof")
        audit = run(
            "quality-replay",
            *inputs,
            contract,
            *data,
            "--contract-sha256",
            out["contract_sha256"],
            "--evidence",
            put("details", self.raw),
            "--out",
            proof,
        )
        self.assertEqual(audit["quality_rejection_sha256"], digest(self.proof))
        args = [
            "reserves",
            "--entry",
            inputs[0],
            put("price", self.entries[0]["price"]),
            "--quality",
            proof,
        ]
        for day in ("2025-01-05", "2025-01-04"):
            entry = reviewed(self.record, self.proof, day)
            args.extend(["--history", inputs[1], put(day, entry["review"]), entry["review_sha256"]])
        brief = run(*args, "--before", "2025-01-05", "--out", str(self.root / "book"))
        self.assertEqual(len(brief["recall"]["records"]), 1)
        self.assertTrue(brief["recall"]["held"])

"""Reversible byte tokenizer and existing screening fixtures only. No engine execution."""

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
from itertools import combinations, product
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_ascend_screen_cases as screening
import switch_large_tokens_cases as large
import switch_rewrite_tokenizer_cases as tiny

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_cohort as cohort
    import switch_ascend_screen as screen
    import switch_joint_evidence as evidence
    import switch_rewrite_dataset as fixed
    from switch_trial import digest


def load(length, batch=1, output=5):
    return dict(input_tokens=length, output_tokens=output, batch=batch, weight=1)


class Cohorts(unittest.TestCase):
    def setUp(self):
        prefix = patch.object(sys, "path", [SCRIPTS, *sys.path])
        prefix.start()
        self.addCleanup(prefix.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.target = tiny.make_bundle(self.folder / "model")
        self.meta = large.tokens.inspect(self.target, {digest("metadata"): tiny._QUESTION})
        self.case = dict(workloads=[load(3, 2), load(4, 1, 6)])

    def test_existing_joint_refs_and_screening_preflight_use_same_slots(self):
        existing = screening.Streaming()
        existing.setUp()
        self.addCleanup(existing.doCleanups)
        rows = [dict(id="r1", prompt="abc"), "time", "def"]
        result = cohort.build(self.target, rows, case=self.case, metadata=self.meta)
        self.assertEqual(result["prompts"], existing.prompts)
        self.assertEqual([[r["id"] for r in g] for g in result["slots"]], [["r1", 3], [2]])
        self.assertNotIn("answer_sha256", json.dumps(result))
        refs = deepcopy(existing.refs)
        for group, slots in zip(refs, result["slots"]):
            for ref, slot in zip(group, slots):
                self.assertEqual(set(slot), {"id", "prompt_sha256", "input_ids_sha256"})
                ref["id"] = slot["id"]
        policy = dict(references=list(map(digest, refs)))
        for i, group in enumerate(refs):
            evidence._references(result["case"], policy, i, group)
        pins = screen.preflight(self.target, self.case, refs, result["prompts"], self.meta)
        self.assertEqual(result["input_pins"], pins)

    def test_true_utf8_bytes_and_shared_qwen_stop_layout(self):
        shared = large.LargeTokens()
        shared.setUp()
        self.addCleanup(shared.doCleanups)
        shared.setup_shared(258)
        meta = large.tokens.inspect(shared.root, shared.one)
        case = dict(workloads=[load(3), load(4)])
        out = cohort.build(shared.root, [" A\r\n", "问"], case=case, metadata=meta)
        self.assertEqual(out["prompts"], [["问"], [" A\r\n"]])
        self.assertEqual(out["slots"][0][0]["prompt_sha256"], sha256("问".encode()).hexdigest())
        with self.assertRaisesRegex(ValueError, "different target"):
            cohort.build(shared.root, [" A\r\n", "问"], case=case, metadata=self.meta)

    def test_exact_arrival_slots_and_no_cross_group_reuse(self):
        w = load(3)
        traffic = dict(
            workload_sha256=digest(w), concurrency=3, arrivals_ms=[0, 0, 5], cache_hit_rate=0
        )
        case = dict(workloads=[w], traffic=[traffic])
        out = cohort.build(self.target, ["abc", "def", "ghi"], case=case)
        self.assertEqual(out["case"], case)
        self.assertEqual(len(out["prompts"][0]), 3)
        with self.assertRaisesRegex(ValueError, "before binding"):
            cohort.build(self.target, ["abc", "def", "ghi"], case=case, discover=True)
        case = dict(workloads=[w, load(3, 2)])
        out = cohort.build(self.target, ["abc", "def", "ghi"], case=case)
        self.assertEqual(out["prompts"], [["abc"], ["def", "ghi"]])
        with self.assertRaises(cohort.CohortShortage) as caught:
            cohort.build(self.target, ["abc", "def", "abc", "xx"], case=case)
        self.assertEqual(caught.exception.needed, {3: 3})
        self.assertEqual(caught.exception.available, {3: 2, 2: 1})

    def test_discovery_avoids_greedy_conflict_and_preserves_input_order(self):
        case = dict(workloads=[load(4, 2), load(3)])
        raw = ["ask", "?", "why"]
        original = deepcopy(case)
        with self.assertRaises(cohort.CohortShortage):
            cohort.build(self.target, raw, case=case)
        out = cohort.build(self.target, raw, case=case, discover=True)
        self.assertEqual(out["prompts"], [["ask", "why"], ["?"]])
        self.assertEqual(out["case"]["workloads"], [load(3, 2), load(1)])
        self.assertEqual(case, original)
        self.assertEqual(out, cohort.build(self.target, raw, case=case, discover=True))
        case.update(baseline=dict(max_model_len=7))
        with self.assertRaises(cohort.CohortShortage):
            cohort.build(self.target, raw, case=case, discover=True)

    def test_discovery_cost_matches_exhaustive_search_under_capacity_limits(self):
        sizes = {2: 2, 4: 1, 5: 2}
        ceilings = {2: 4, 4: 5, 5: 6}
        for counts in product((1, 2), repeat=6):
            pool = dict(enumerate(counts, 1))
            feasible = [
                dict(zip(sizes, lengths))
                for lengths in combinations(pool, len(sizes))
                if all(pool[x] >= sizes[n] and x <= ceilings[n] for n, x in zip(sizes, lengths))
            ]

            def cost(assignment):
                return sum(abs(k - v) * sizes[k] for k, v in assignment.items())

            if feasible:
                got = cohort._assign(sizes, pool, ceilings, True)
                self.assertIn(got, feasible)
                self.assertEqual(cost(got), min(map(cost, feasible)))
            else:
                with self.assertRaises(cohort.CohortShortage):
                    cohort._assign(sizes, pool, ceilings, True)

    def test_no_labels_foreign_bundle_padding_or_reused_ids(self):
        case = dict(workloads=[load(3)])
        for raw in (
            [dict(prompt="abc", answer="yes")],
            [dict(prompt="abc", answer_sha256=digest("x"))],
            [dict(id=1, prompt="abc"), dict(id=1, prompt="def")],
            ["  "],
            [dict(prompt="abc", question="def")],
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                cohort.build(self.target, raw, case=case)
        with self.assertRaisesRegex(ValueError, "wrong target"):
            cohort.build(
                self.target,
                ["abc"],
                case=dict(
                    case, checkpoints={"target": {"tokenizer_bundle_sha256": digest("other")}}
                ),
            )
        for raw in (["abcd"], ["ab"]):
            with self.assertRaises(cohort.CohortShortage):
                cohort.build(self.target, raw, case=case)

    def test_raw_jsonl_excludes_official_and_duplicate_prompts(self):
        with self.assertRaisesRegex(ValueError, "independent"):
            cohort.build(self.target, fixed.DATA, case=self.case)
        physical = next(iter(fixed.corpus().values()))
        path = self.folder / "independent.jsonl"
        data = b"\r\n".join(
            json.dumps(dict(question=value, answer="")).encode()
            for value in (physical, "abc", "time", "abc", "def")
        )
        path.write_bytes(data)
        case = self.folder / "case.json"
        case.write_text(json.dumps(self.case))
        out = self.folder / "cohort.json"
        args = [
            "--case",
            str(case),
            "--target",
            str(self.target),
            "--rows",
            str(path),
            "--out",
            str(out),
        ]
        log = StringIO()
        with redirect_stdout(log):
            cohort.main(args)
        result = json.loads(out.read_bytes())
        self.assertEqual(result["source_sha256"], sha256(data).hexdigest())
        self.assertEqual(result["excluded"], dict(fixed_overlap=1, duplicate_prompt=1))
        self.assertEqual(result["prompts"], [["abc", "def"], ["time"]])
        self.assertEqual(result["slots"][0][1]["id"], 5)
        self.assertNotIn("prompts", json.loads(log.getvalue()))
        self.assertEqual(path.read_bytes(), data)
        self.assertEqual(sha256(fixed.DATA.read_bytes()).hexdigest(), fixed.SHA256)
        with self.assertRaises(FileExistsError):
            cohort.main(args)


if __name__ == "__main__":
    unittest.main()

"""Host-only tests. Synthetic SSE, first22 and four rank traces, no accelerator."""
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import first57 as f


def case(value=909090909):
    return dict(ids=[value]*512, request="private-request")


class Comparison(unittest.TestCase):
    def test_equal_placement_is_not_equal_cohort(self):
        def sample(key="dec", token=123, draft="draft", q=2):
            rows = [[key, 65536, q, 1], ["pre", 0, 7168, 0]]
            frame = dict(rows=rows, results=[[1, False, "x", "x", draft], [1, None, "y", "y", None]])
            records = f.cohorts([frame], {key: case(token), "pre": case()})
            return dict(peers=records["pre"], worker=2, history=[(0, 7168, 1, 2, 7170, 2)],
                        query_rows=7168+q, slot=1, score_rows=3, flat=2)

        a = sample()
        self.assertTrue(all(f.placement(a, sample()).values()))
        b = f.placement(a, sample(key="other"))
        self.assertTrue(b["placement"] and b["shape"])
        self.assertFalse(b["ordered_membership"] or b["logical_context"])
        for x in (sample(token=234), sample(draft="new")):
            b = f.placement(a, x)
            self.assertTrue(b["placement"] and b["shape"] and b["ordered_membership"])
            self.assertFalse(b["final_context"] or b["logical_context"])
        self.assertFalse(f.placement(a, sample(q=1))["final_row_count"])

    def test_stages_and_rank_coverage(self):
        loc = dict(row=0, total=7168, local=42, length=2304)
        a = dict(inputs=["x"]*4, local_sums=["l"]*4, reduced="same", loc=loc)
        b = dict(a, reduced="other", loc=dict(loc, local=0, length=7168))
        r = f.anchor(a, b)
        self.assertEqual((r["first"], r["after_ranks"]), ("reduction", [0, 1, 2, 3]))
        self.assertTrue(r["same_row"] and r["same_height"])
        self.assertFalse(r["same_effective_height"] or r["same_local_row"])
        b["local_sums"] = ["l", "changed", "l", "changed"]
        r = f.anchor(a, b)
        self.assertEqual((r["first"], r["before_ranks"]), ("local", [1, 3]))
        b["inputs"] = ["x"]*3+["changed"]
        r = f.anchor(a, b)
        self.assertEqual((r["first"], r["input_ranks"]), ("input", [3]))
        b["inputs"].pop()
        with self.assertRaises(f.Invalid):
            f.anchor(a, b)

    def test_first_output_is_one_based(self):
        a = case()
        b = case()
        self.assertIsNone(f.first_difference(a, b))
        b["ids"][-1] += 1
        self.assertEqual(f.first_difference(a, b), 512)
        b["ids"][0] += 1
        self.assertEqual(f.first_difference(a, b), 1)
        b["request"] += "drift"
        with self.assertRaises(f.Invalid):
            f.first_difference(a, b)
        b = case()
        b["ids"].pop()
        with self.assertRaises(f.Invalid):
            f.first_difference(a, b)

    def test_cli_failure_has_no_unsafe_exception_text(self):
        with patch.object(f, "readers", side_effect=ValueError("private data")), \
                patch.object(sys, "argv", ["first57.py", "."]), \
                patch.object(sys, "stdout", new_callable=StringIO) as out:
            self.assertEqual(f.main(), 3)
        self.assertNotIn("private", out.getvalue())
        self.assertEqual(json.loads(out.getvalue())["status"], "incomplete_evidence")


class SyntheticTraces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_probe23 as fixture
        base = Path(__file__).resolve().parent
        with patch.object(sys, "path", list(sys.path)):
            cls.p, cls.obs = f.readers(base, base)
        source = fixture.TestLaunch()
        source.setUp()
        cls.addClassCleanup(source.doCleanups)
        cls.raw, cls.arms = {}, {}
        for role, name in (("Aobs", "native38"), ("Bobs", "free41")):
            live, owner, _ = source.observed(role)
            root = owner/role
            plan = cls.obs.fc.read(root/"ENTRY_PLAN.json")
            summary = live[0]["summary"]
            cases = {cls.obs.token_hash(k): row for k, row in zip(source.ctx.prompts, live[0]["rows"])}
            args = root, cases, plan, summary, cls.p, cls.obs
            cls.raw[name] = args
            records, proj = f.observe(*args)
            cls.arms[name] = NS(rows=dict(zip(f.KEYS, cases.values())), first=records, proj=proj)
        cls.arms["A"] = NS(rows=cls.arms["native38"].rows)
        http = dict(first_differences=[dict(key="request-04", first_difference=1)],
                    exact_streams=33, measured_exact=31)
        cls.arms["m53"] = NS(rows=cls.arms["free41"].rows, http=http)
        cls.pairs = [("native38", "free41")]

    def test_complete_real_reader_paths_and_privacy(self):
        result = f.report(self.arms, self.pairs)
        counts = result["comparisons"]["native38/free41"]
        self.assertEqual(counts["anchors"], {"equal": 352, "reduction": 32})
        self.assertEqual(counts["changed_first_with_reduction_anchor"], ["request-04"])
        self.assertEqual(len(result["rows"]), 32)
        self.assertEqual(set(result["focus"]), {"request-01", "request-23"})
        self.assertEqual(result["rows"]["request-04"]["first_output_diff_vs_m53"],
                         {"A": 1, "native38": 1, "free41": None})
        self.assertEqual(result["m53_vs"]["A"]["exact_512"], 31)
        self.assertNotIn("m53", result["focus"]["request-01"]["observation"])
        self.assertFalse(any(result[k] for k in
                             ("numerical_gate_passed", "causal_attribution", "performance_credit", "formal")))
        self.assertEqual(result["s53_original_audit_exit"], 2)
        text = json.dumps(result)
        for field in ("token_ids", "sha256", "private", "synthetic-", "a"*64, "b"*64,
                      self.arms["free41"].first["request-01"]["choice"],
                      self.arms["native38"].first["request-23"]["prompt"]):
            self.assertNotIn(field, text)
        self.assertNotIn("rows", f.report(self.arms, self.pairs, "summary"))
        self.assertEqual(list(f.report(self.arms, self.pairs, "request-23")["focus"]), ["request-23"])

    def test_sse_binding_and_sealed_diff(self):
        bad = deepcopy(self.arms["m53"])
        bad.http["first_differences"][0]["first_difference"] = 2
        with self.assertRaisesRegex(f.Invalid, "archived"):
            f.emissions(dict(self.arms, m53=bad))
        bad = deepcopy(self.arms["free41"])
        bad.first["request-01"]["choice"] = "other"
        with self.assertRaisesRegex(f.Invalid, "sample vs SSE"):
            f.pair(self.arms["native38"], bad, "request-01")

    def test_tampered_after_or_slot_is_rejected(self):
        args = self.raw["free41"]
        for file, field in (("q38_projection23/rank-3.jsonl", "after"),
                            ("q38_first22/rank-0.jsonl", "slot")):
            path = args[0]/file
            before = path.read_bytes()
            lines = before.splitlines()
            item = json.loads(lines[1])
            if field == "after":
                item["samples"][0]["after"] = "f"*64
            else:
                item["slot"] += 1
            lines[1] = json.dumps(item).encode()
            try:
                path.write_bytes(b"\n".join(lines)+b"\n")
                with self.assertRaises(ValueError):
                    f.observe(*args)
            finally:
                path.write_bytes(before)

    def test_real_transport_parser(self):
        # The reusable fixture uses one-integer prompts. Give a private test
        # copy full Q64 length and recompute synthetic request receipt pins.
        from tempfile import TemporaryDirectory
        import shutil
        obs = self.obs
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"Aobs"
            client = root/"client"
            shutil.copytree(self.raw["native38"][0]/"client", client)
            hashes = []
            for i, key in enumerate(f.KEYS):
                folder = client/key
                request = folder/"request.json"
                request.write_bytes(json.dumps(dict(prompt=[i]*f.LENGTH)).encode())
                hashes.append(obs.digest(request))
                receipt = folder/"receipt.json"
                r = obs.fc.read(receipt)
                receipt.write_bytes(json.dumps(dict(r, request_sha256=hashes[-1])).encode())
            inputs = ("synthetic", obs.fc.sha("".join(hashes).encode()), 0)
            with patch.dict(obs.fc.INPUTS, {f.LENGTH: inputs}):
                self.assertEqual(len(f.transport(root, obs)), 34)
                path = client/f.KEYS[0]/"response.sse"
                path.write_bytes(path.read_bytes()[:-10])
                with self.assertRaises(ValueError):
                    f.transport(root, obs)


if __name__ == "__main__":
    unittest.main()

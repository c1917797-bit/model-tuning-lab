"""Synthetic, in-memory checks. No external files, tokenizer or inference."""

import json
import unittest
from unittest.mock import MagicMock, Mock, patch

import prefix_longbench as lb


class HistoricalEvidenceTest(unittest.TestCase):
    def test_archived_prompt_and_coverage(self):
        # 620983e2 experiment-hypic-qwen36.json, provenance.longbench_v2.
        self.assertEqual(lb.sha(lb.PROMPT.encode()),
                         "f83e3a6a0b6dadd20aa0b1098ae6b2e17a97ad85332c11f93f0b9baa9da97be1")
        self.assertEqual(set(lb.ANCHORS), {0, 48, 59, *range(64, 96), 126})
        self.assertEqual(len(set(key for key, _ in lb.ANCHORS.values())), 36)
        self.assertEqual(len(lb.PROMPT_LENGTHS), 57)
        self.assertEqual(lb.PROMPT_LENGTHS[48], 39642)
        self.assertEqual(lb.PROMPT_LENGTHS[55], 10352)
        self.assertEqual(lb.PROMPT_TOTAL * 3, 8901843)


class LongBenchAuditTest(unittest.TestCase):
    def setUp(self):
        anchors = {i: (f"test-{i}", 110 + i) for i in (0, 59, 126)}
        lengths = {0: 110, 2: 112, 59: 169, 126: 236}
        patches = patch.multiple(lb, ANCHORS=anchors, PROMPT_LENGTHS=lengths,
                                 MIN_MEDIAN_MAX=(110, 173, 236), PROMPT_TOTAL=21971)
        patches.start()
        self.addCleanup(patches.stop)
        self.rows = [
            dict(_id=f"test-{i}", difficulty="easy" if i < 43 else "hard",
                 length="short" if i < 128 else "medium", context=str(i), question="?",
                 choice_A="A", choice_B="B", choice_C="C", choice_D="D")
            for i in range(129)
        ]
        self.out = MagicMock()

    @staticmethod
    def count(text):
        is_ais = "<text>" in text
        i = int(text.split("<text>")[1].split("</text>")[0] if is_ais else text)
        return (100 if is_ais else 50) + i + (50000 if i >= 127 else 0)

    def test_exact_bytes_and_no_overwrite(self):
        selected = [dict(r, _input_length=100 + i) for i, r in enumerate(self.rows[:127])]
        body = json.dumps(selected, ensure_ascii=False, indent=4).encode() + b"\n"
        report = lb.inspect_public(self.rows)
        with patch.object(lb, "HISTORICAL", lb.sha(body)):
            lb.recover(self.rows, self.count, self.out, report)
        self.assertEqual(report["status"], "exact_historical_bytes_recovered")
        self.assertEqual(report["input_length_method"], "ais_text")
        self.out.open.assert_called_once_with("xb")
        self.out.open.return_value.__enter__.return_value.write.assert_called_once_with(body)
        self.assertTrue(all("_input_length" not in r for r in self.rows))
        self.assertEqual(lb.verify_original(self.rows, selected)["historical"]["rows"], 127)
        selected[12]["context"] = "changed"
        with self.assertRaisesRegex(ValueError, "content"):
            lb.verify_original(self.rows, selected)

    def test_anchor_agreement_without_exact_hash_never_writes(self):
        report = lb.inspect_public(self.rows)
        lb.recover(self.rows, self.count, self.out, report)
        self.assertEqual(report["public"]["length_difficulty"]["short"]["easy"], 43)
        self.assertEqual(report["tokenized_scope"]["rows"], 128)
        self.assertEqual(report["status"], "not_recovered")
        self.assertGreater(report["attempts"], 0)
        self.out.open.assert_not_called()

    @staticmethod
    def small_count(text):
        return LongBenchAuditTest.count(text) % 50000

    def test_two_exclusions_unique_proxy_only(self):
        report = lb.inspect_public(self.rows)
        proxy = MagicMock()
        lb.recover(self.rows, self.small_count, self.out, report, all_lengths=True, proxy=proxy)
        self.assertEqual(report["distinct_ordered_subsets"], 1)
        self.assertEqual(report["status"], "not_recovered")
        self.out.open.assert_not_called()
        proxy.open.assert_called_once_with("xb")
        content = json.loads(proxy.open.return_value.__enter__.return_value.write.call_args.args[0])
        self.assertFalse(content["historical_verified"])
        self.assertEqual(content["ordered_public_ids"], [r["_id"] for r in self.rows[:127]])
        self.assertEqual(content["union_ids"], content["candidates"][0]["ids"])
        self.assertEqual(content["candidates"][0]["excluded_from_union"], [])
        self.assertNotIn("context", content)

    def test_total_disambiguates_without_discarding_ensemble(self):
        extra = self.rows.pop()
        extra["context"] = "120"
        self.rows.insert(100, extra)
        report = lb.inspect_public(self.rows)
        proxy, ensemble = MagicMock(), MagicMock()
        with patch.object(lb, "try_serializations", return_value=False), \
                patch.object(lb, "PROMPT_TOTAL", 21972):
            lb.recover(self.rows, self.small_count, self.out, report, all_lengths=True,
                       proxy=proxy, ensemble=ensemble)
        manifests = [json.loads(m.open.return_value.__enter__.return_value.write.call_args.args[0])
                     for m in (proxy, ensemble)]
        one, all_sets = manifests
        self.assertEqual(one["schema"], all_sets["schema"])
        self.assertEqual(report["matching_prompt_total"], 1)
        self.assertEqual(report["status"], "not_recovered")
        self.assertEqual(len(one["candidates"]), 1)
        self.assertEqual(len(one["union_ids"]), 127)
        self.assertEqual(len(all_sets["union_ids"]), 128)
        self.assertEqual(one["excluded_from_alternative_union"], ["test-119"])
        matches = [c for c in all_sets["candidates"] if c["matches_archived_prompt_total"]]
        self.assertEqual([c["ids"] for c in matches], [one["union_ids"]])
        self.assertFalse(one["historical_verified"])
        self.out.open.assert_not_called()

    def test_mismatched_total_prevents_proxy(self):
        report = lb.inspect_public(self.rows)
        proxy = MagicMock()
        with patch.object(lb, "PROMPT_TOTAL", 21972):
            lb.recover(self.rows, self.count, self.out, report, proxy=proxy)
        self.assertEqual(report["distinct_ordered_subsets"], 1)
        self.assertEqual(report["matching_prompt_total"], 0)
        proxy.open.assert_not_called()

    def test_ambiguous_proxy_not_written(self):
        extra = self.rows.pop()
        extra["context"] = "120"
        self.rows.insert(100, extra)
        report = lb.inspect_public(self.rows)
        proxy = MagicMock()
        ensemble = MagicMock()
        with patch.object(lb, "try_serializations", return_value=False):
            lb.recover(self.rows, self.small_count, self.out, report, all_lengths=True, proxy=proxy,
                       ensemble=ensemble, tokenize=lambda text: [3] * (self.small_count(text) + 10))
        self.assertGreater(report["distinct_ordered_subsets"], 1)
        self.assertEqual(report["candidates"]["ais_chat"][40000]["surviving"]["examined"], 8256)
        proxy.open.assert_not_called()
        self.out.open.assert_not_called()
        ensemble.open.assert_called_once_with("xb")
        x = json.loads(ensemble.open.return_value.__enter__.return_value.write.call_args.args[0])
        self.assertFalse(x["historical_verified"])
        self.assertEqual(len(x["candidates"]), report["distinct_ordered_subsets"])
        self.assertEqual(len(x["union_ids"]), 128)
        self.assertEqual(report["status"], "not_recovered")
        for c in x["candidates"]:
            self.assertEqual(len(c["ids"]), 127)
            self.assertEqual(set(c["ids"]) | set(c["excluded_from_union"]), set(x["union_ids"]))
            self.assertEqual(c["compact_token_arrays_bytes"], c["chat_tokens"] * 2 + 127)

    def test_two_exclusions_exact_match_beats_proxy(self):
        selected = [dict(r, _input_length=110+i) for i, r in enumerate(self.rows[:127])]
        body = json.dumps(selected, ensure_ascii=False).encode()
        report = lb.inspect_public(self.rows)
        proxy = MagicMock()
        with patch.object(lb, "HISTORICAL", lb.sha(body)):
            lb.recover(self.rows, self.small_count, self.out, report, all_lengths=True, proxy=proxy)
        self.assertEqual(report["omitted_indices"], (127, 128))
        self.out.open.return_value.__enter__.return_value.write.assert_called_once_with(body)
        proxy.open.assert_not_called()

    def test_population_median_is_required(self):
        report = lb.inspect_public(self.rows)
        proxy = MagicMock()
        with patch.object(lb, "MIN_MEDIAN_MAX", (110, 171, 236)):
            lb.recover(self.rows, self.small_count, self.out, report, all_lengths=True, proxy=proxy)
        self.assertEqual(report["distinct_ordered_subsets"], 0)
        self.assertEqual(report["attempts"], 0)
        proxy.open.assert_not_called()
        self.out.open.assert_not_called()

    def test_hash_timeout_rejects_unverified_output(self):
        report = {"attempts": 0}
        self.assertFalse(lb.try_serializations(self.rows, [(127, 128)], self.out, report, -1))
        self.assertIn("CPU budget", report["stop"])
        self.assertEqual(report["attempts"], 0)
        self.out.open.assert_not_called()

    def test_bad_prompt_offsets_stop_after_three(self):
        count = Mock(side_effect=[100, 158, 226])
        report = lb.inspect_public(self.rows)
        lb.recover(self.rows, count, self.out, report)
        self.assertEqual(count.call_count, 3)
        self.assertEqual(report["attempts"], 0)
        self.assertIn("offsets", report["stop"])
        self.out.open.assert_not_called()

    def test_source_order_and_missing_id(self):
        self.rows.reverse()
        report = lb.inspect_public(self.rows)
        count = Mock()
        lb.recover(self.rows, count, self.out, report)
        self.assertIn("order", report["stop"])
        count.assert_not_called()
        with self.assertRaisesRegex(ValueError, "missing"):
            lb.inspect_public(self.rows[:-1])

    def test_duplicate_ids_and_wrong_sha(self):
        path = Mock()
        path.read_bytes.return_value = b'[{"_id": "test"}, {"_id": "test"}]'
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            lb.read_pinned(path, lb.PUBLIC, 2)
        with self.assertRaisesRegex(ValueError, "distinct"):
            lb.read_pinned(path, lb.sha(path.read_bytes()), 2)

    def test_wrong_category_or_secondary_length_rejects_before_hashing(self):
        with patch.dict(lb.PROMPT_LENGTHS, {2: 9999}):
            report = lb.inspect_public(self.rows)
            lb.recover(self.rows, self.count, self.out, report)
            self.assertEqual(report["attempts"], 0)
        self.rows[0]["difficulty"] = "hard"
        report = lb.inspect_public(self.rows)
        lb.recover(self.rows, self.count, self.out, report, all_lengths=True)
        self.assertEqual(report["tokenized_scope"]["rows"], 129)
        self.assertEqual(report["attempts"], 0)
        self.out.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()

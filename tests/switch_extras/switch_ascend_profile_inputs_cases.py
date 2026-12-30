"""Use the local reversible tokenizer to bind diagnostic IDs to reviewed screen slots."""

from copy import deepcopy
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_large_tokens_cases as large

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_cohort_source as source
    import switch_ascend_screen as screen
    import switch_rewrite_dataset as fixed
    from switch_trial import digest


@unittest.skipUnless(importlib.util.find_spec("tokenizers"), "local tokenizer dependency")
class ProfileInputs(unittest.TestCase):
    def setUp(self):
        prefix = patch.object(sys, "path", [SCRIPTS, *sys.path])
        prefix.start()
        self.addCleanup(prefix.stop)
        fixture = large.LargeTokens()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.setup_shared(258)
        self.root = fixture.root
        self.meta = large.tokens.inspect(self.root, fixture.one)
        self.encoder = source._encoder(self.root, {}, self.meta)[0]
        self.bind([["问", "ABC"], [" A\r\n"]])

    def bind(self, groups):
        self.refs = [
            [
                dict(id=i, prompt_sha256=sha256(text.encode()).hexdigest(), answer_sha256=digest(i))
                for i, text in enumerate(group)
            ]
            for group in groups
        ]
        self.case = dict(
            workloads=[
                dict(
                    batch=len(g),
                    input_tokens=len(self.encoder.encode(g[0], add_special_tokens=False).ids),
                    output_tokens=5,
                    weight=1,
                )
                for g in groups
            ]
        )
        self.prompts = [dict(reversed(list(enumerate(g)))) for g in groups]

    def collect(self):
        return screen.profile_inputs(self.root, self.case, self.refs, self.prompts, self.meta)

    def check(self):
        return screen.check_profile_inputs(
            self.case, self.refs, self.prompts, self.encoder, self.meta
        )

    def test_exact_slot_order_and_single_encoding_for_approved_shared_stop_tokenizer(self):
        expected = screen.preflight(self.root, self.case, self.refs, self.prompts, self.meta)
        pins, ids = self.collect()
        self.assertEqual(pins, expected)
        self.assertEqual([[len(row) for row in group] for group in ids], [[3, 3], [4]])
        for rows, refs in zip(ids, self.refs):
            for row, ref in zip(rows, refs):
                self.assertIs(type(row), list)
                self.assertEqual(digest(row), pins[ref["prompt_sha256"]])
        from unittest.mock import Mock

        self.encoder = Mock(wraps=self.encoder)
        self.assertEqual(self.check(), (pins, ids))
        self.assertEqual(self.encoder.encode.call_count, 3)

    def test_rejects_repeated_inputs_and_unapproved_slot_content(self):
        self.bind([["ABC"], ["ABC"]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.collect()
        self.prompts[1][0] = "XYZ"
        with self.assertRaisesRegex(ValueError, "altered"):
            self.collect()

    def test_rejects_fixed_raw_text_even_with_a_different_metadata_sample(self):
        self.bind([[next(iter(fixed.corpus().values()))]])
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.collect()

    def test_rejects_either_kind_of_fixed_identity_collision(self):
        original = deepcopy(self.meta)
        for field, pin in (
            ("prompt_sha256", self.refs[0][0]["prompt_sha256"]),
            ("input_ids_sha256", digest(self.encoder.encode("ABC", add_special_tokens=False).ids)),
        ):
            self.meta = deepcopy(original)
            next(iter(self.meta["requests"].values()))[field] = pin
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "overlap"):
                self.collect()

    def test_wrong_sidecars_version_or_missing_fixed_identity(self):
        original = deepcopy(self.meta)
        for field in ("tokenizer_bundle_sha256", "tokenizer_json_sha256", "tokenizers_version"):
            self.meta = dict(original, **{field: digest("wrong")})
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.collect()
        self.meta = dict(original, requests={})
        with self.assertRaises(ValueError):
            self.collect()

    def test_recheck_sidecars_after_encoding(self):
        self.assertEqual(
            self.collect(),
            screen.profile_inputs(str(self.root), self.case, self.refs, self.prompts, self.meta),
        )
        check = screen.check_profile_inputs

        def mutate(*args):
            output = check(*args)
            path = self.root / "tokenizer_config.json"
            path.write_bytes(path.read_bytes() + b"\n")
            return output

        with patch.object(screen, "check_profile_inputs", mutate):
            with self.assertRaisesRegex(ValueError, "changed during encoding"):
                self.collect()

    def test_no_out_of_bounds_padding_truncation_or_lossy_normalization(self):
        from tokenizers import normalizers

        self.meta["vocab_size"] = 1
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            self.check()
        self.meta["vocab_size"] = 259
        self.bind([["ABC"]])
        self.encoder.enable_padding(length=4)
        self.case["workloads"][0]["input_tokens"] = 4
        with self.assertRaisesRegex(ValueError, "padding"):
            self.check()
        self.encoder.no_padding()
        self.encoder.enable_truncation(max_length=2)
        self.case["workloads"][0]["input_tokens"] = 2
        with self.assertRaisesRegex(ValueError, "truncation"):
            self.check()
        self.encoder.no_truncation()
        self.encoder.normalizer = normalizers.Lowercase()
        self.case["workloads"][0]["input_tokens"] = 3
        with self.assertRaisesRegex(ValueError, "lossy"):
            self.check()

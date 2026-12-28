import json
import unittest
from hashlib import sha256

from duplicate328 import observation, packet_hash, summarize


def example(i, token=117, stop=None, correct=True, missing=False, seed=0, prompt=1234567):
    text = "private text"
    ids = [token]
    request = dict(prompt=[[i], [prompt]], model="test", seed=seed)
    row = dict(ordinal=i, ids=packet_hash(ids), length=1, text=sha256(text.encode()).hexdigest(),
               finish="stop", correct=correct, missing=missing)
    return observation(request, [prompt], (ids, text, "stop", stop), row)


class DuplicateTest(unittest.TestCase):
    def test_modal_bound_and_no_leakage(self):
        x = summarize([example(7), example(8), example(2, 118, correct=False),
                       example(4, 119, correct=False, missing=True)])
        self.assertEqual(x["repeated_rows"], 4)
        self.assertEqual(x["ids"]["min_mismatches_if_fixed"], 2)
        self.assertEqual(x["response"], x["ids"])
        self.assertEqual(x["frozen_correct"]["ordinals"], [[2, 4, 7, 8]])
        self.assertNotIn("private", json.dumps(x))
        self.assertNotIn("1234567", json.dumps(x))
        self.assertNotIn(example(7)[0], json.dumps(x))

    def test_stop_and_parse_status_separate(self):
        x = summarize([example(1, correct=False), example(2, stop=0, correct=False)])
        self.assertEqual(x["ids"]["groups"], 0)
        self.assertEqual(x["response"]["groups"], 1)
        y = summarize([example(1, correct=False), example(2, 118, correct=False, missing=True)])
        self.assertEqual(y["frozen_correct"]["groups"], 0)
        self.assertEqual(y["frozen_correct_wrong_missing"]["groups"], 1)

    def test_sampling_and_prompt_identity(self):
        x = summarize([example(1), example(2, seed=1), example(3, prompt=5)])
        self.assertEqual(x["unique_inputs"], 3)
        self.assertEqual(x["repeated_groups"], 0)
        self.assertEqual(x["ids"]["min_mismatches_if_fixed"], 0)

    def test_bad_evidence(self):
        with self.assertRaises(ValueError):
            summarize([example(1), example(1)])
        with self.assertRaises(ValueError):
            example(1, missing=True)

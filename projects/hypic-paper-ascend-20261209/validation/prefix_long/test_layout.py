import unittest
from types import SimpleNamespace as NS
from pathlib import Path
from row_layout import place, fingerprint
from stage_layout import layout_sources


class Batch:
    def __init__(self, names):
        self.req_ids = list(names)
        self.req_id_to_index = {r:i for i,r in enumerate(names)}
        self.num_computed_tokens_cpu = [4]*len(names)
        self.num_prompt_tokens = [4]*len(names)

    def swap_states(self, i, j):
        a,b = self.req_ids[i], self.req_ids[j]
        self.req_ids[i], self.req_ids[j] = b,a
        self.req_id_to_index[a], self.req_id_to_index[b] = j,i


class TestLayout(unittest.TestCase):
    def make(self, rows):
        runner = NS(input_batch=Batch(list(rows)),
                    requests={r:NS(prompt_token_ids=p) for r,p in rows.items()})
        return runner, NS(num_scheduled_tokens={k:1 for k in rows})

    def test_batch_is_not_rescheduled(self):
        rows = {"x":[1,2,3,4], "y":[4,3,1,1], "z":[7,5,0,9]}
        expected = sorted(rows, key=lambda x:fingerprint(rows[x]))
        for data in (rows, dict(reversed(list(rows.items())))):
            runner, step = self.make(data)
            before, after = place(runner, step)
            self.assertEqual(list(before),list(data))
            self.assertEqual(list(after),expected)
            self.assertEqual(list(step.num_scheduled_tokens),list(before))
            self.assertIsNone(place(runner, step))

    def test_no_mixed_or_spec(self):
        r, s = self.make({"1":[3]*4, "0":[2]*4})
        s.scheduled_spec_decode_tokens={"0":[12]}
        self.assertIsNone(place(r, s))
        s.scheduled_spec_decode_tokens={}
        r.input_batch.num_computed_tokens_cpu[0] = 3
        self.assertIsNone(place(r,s))
        r.input_batch.num_computed_tokens_cpu[0] = 4
        s.num_scheduled_tokens["0"] = 2
        self.assertIsNone(place(r,s))

    def test_ties(self):
        r, s = self.make({"b":[9]*4, "a":[9]*4})
        self.assertEqual(place(r,s), (("b","a"),("b","a")))

    def test_render(self):
        for f, data in layout_sources(Path(__file__).parent).items():
            compile(data, f, "exec")


if __name__=="__main__":
    unittest.main()

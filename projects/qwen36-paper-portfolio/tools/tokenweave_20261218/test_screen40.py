"""Host-independent checks for historical comparisons and wait-only accounting."""
import unittest
from copy import deepcopy

import audit_observe
import native40
import wait40


class Native(unittest.TestCase):
    def test_tied_reference_cannot_silently_count_as_s38(self):
        ref = audit_observe.token_hash([3])
        new = audit_observe.token_hash([7])
        r = dict(worker_rank=9, step=644, slot=2, query_rows=7340, history=[1],
                 offset=4, margin=0., top1=ref, top2=new, choice=new)
        x = native40.position(r,7,3)
        self.assertTrue(x["tied_top_two"] and x["chosen_top2"])
        self.assertEqual((x["reference_rank_in_native"],x["target_rank_in_native"]),(1,2))
        self.assertIsNone(native40.position(r,8,3)["target_rank_in_native"])
        self.assertFalse(any(value in (ref,new) for value in x.values()))

    def test_same_last_chunk_different_history(self):
        raw = dict(prompt="a", request="q", top1="x", top2="y", choice="x", history=[(0,4),(4,2)],
                   hidden="h", logits="z", shape="f")
        a = dict(name="left", initial={"r":raw})
        b = deepcopy(a)
        b.update(name="right")
        b["initial"]["r"].update(history=[(0,3),(4,2)],hidden="y",choice="y")
        x = native40.contrast(a,b,"r")
        self.assertEqual(x["first_different_chunk"],1)
        self.assertTrue(x["emission_slot_equal"])
        self.assertFalse(x["history_equal"] or x["same_choice"] or x["hidden_equal"])
        b["initial"]["r"]["prompt"] = "unrelated"
        with self.assertRaisesRegex(ValueError,"inputs"):
            native40.contrast(a,b,"r")

    def test_mismatch_and_first_token_inventory(self):
        base = dict(name=native40.a.BASELINE, role="native", core=0, warm=(),
                    submit=list(range(32)), first=list(range(32)),
                    initial={},ids=[[0]*512 for _ in range(32)])
        target = deepcopy(base)
        target.update(name="new",role="verify")
        for i in range(27):
            target["ids"][i][0 if i in (1,23) else 7] = 5
        observed = deepcopy(base)
        observed.update(name="watch",role="observe")
        ordered = deepcopy(base)
        ordered.update(name="order",role="ordered")
        rows=[base,target,observed,ordered]
        a=native40.comparison(rows)
        self.assertEqual(a["arms"][1]["exact_vs_ref"],5)
        self.assertFalse(a["new_acceptance"] or a["causal_attribution"] or a["formal"])
        self.assertEqual(a["descriptive_only"]["native"]["also_seen_full_stream"],[])
        target["ids"][1][0]=0
        with self.assertRaisesRegex(ValueError,"unexpected S38"):
            native40.comparison(rows)
        with self.assertRaisesRegex(ValueError,"repeated owner"):
            native40.comparison(rows+[base])


class Wait(unittest.TestCase):
    def fixture(self):
        return dict(waits=[[4,7]]+[[10,10.25]]*5,
                    main=[[8+2*i,9+2*i] for i in range(9)],
                    comm=[[1,2,2.5] for _ in range(6)])

    def test_initial_wait_excluded(self):
        x=wait40.one(self.fixture())
        self.assertEqual(x["wait0"],3)
        self.assertEqual(x["other_wait"],1.25)
        self.assertEqual(x["mlp_delta"],0)
        self.assertEqual(x["addnorm"],2.5)

    def test_invalid_intervals(self):
        f=self.fixture()
        f["comm"][3]=[1,2,11]
        with self.assertRaisesRegex(ValueError,"order"):
            wait40.one(f)
        f=self.fixture()
        f["waits"][0]=[1,float("nan")]
        with self.assertRaisesRegex(ValueError,"invalid"):
            wait40.one(f)
        f=self.fixture()
        f["waits"].pop()
        with self.assertRaisesRegex(ValueError,"event scope"):
            wait40.one(f)


if __name__ == "__main__":
    unittest.main()

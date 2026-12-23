"""Cross-run evidence must never combine partial answers into a full match."""
from unittest import TestCase
import cross148 as x


def sample():
    return {w:{a:dict(owner=w+a,env="e",items={
             str(k):dict(task="GSM8K",body=str(k),ids=[0,5,8]) for k in x.KEYS})
             for a in ("A","B")} for w in x.WAVES}


class Cross(TestCase):
    def test_equal_or_length_only(self):
        self.assertIsNone(x.alternate_prefix([1],[1],{}))
        self.assertTrue(x.alternate_prefix([1],[1,2],{})["length_only"])

    def test_first_must_match_prefix(self):
        result=x.alternate_prefix([8,2,4],[8,3,7],
                                  {"partial":[8,3,2],"suffix":[6,3,7],"exact":[8,3,7]})
        self.assertEqual(result["native_prefix"],{"partial":3,"exact":None})

    def test_same_token_can_occur_in_different_contexts(self):
        waves=sample()
        waves["57"]["B"]["items"]["0"]["ids"]=[0,3,9]
        waves["136"]["A"]["items"]["0"]["ids"]=[0,3,8]
        cross=x.compare(waves,{})
        row=cross["cases"][0]
        self.assertEqual(row["native_first"]["57_136"],2)
        self.assertEqual(row["within_wave_first"]["57"],2)
        self.assertEqual(row["other_native_exact"]["57"],[])
        self.assertEqual(row["other_native_through_first"]["57"]["native_prefix"],{"136":3})
        self.assertFalse(cross["lossless"] or cross["formal"] or cross["causal"])

    def test_reject_different_body_or_owner(self):
        for what in ("body","owner","env"):
            w=sample()
            b=w["137"]["B"]
            if what=="body":
                b["items"]["0"]["body"]="another"
            else:
                b[what]="57A"
            with self.assertRaises(ValueError):
                x.compare(w,{})

    def test_serial(self):
        w=sample()
        d={"0":dict(body="0",digest=x.sha256(b"[0,5,8]").hexdigest())}
        self.assertTrue(all(x.compare(w,d)["serial_matches"]["0"].values()))
        d["0"]["body"]="different"
        with self.assertRaises(ValueError):
            x.compare(w,d)

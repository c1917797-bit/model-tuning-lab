"""Offline regression for S127 source composition and evidence boundaries."""
from unittest.mock import patch
import unittest

import chain127 as c
import state127 as s


class Compose(unittest.TestCase):
    def test_two_independent_edits(self):
        blob=b"def fake():\n"+s.observe97.ANCHOR+b"\n            return answer\n"
        live=blob.replace(b"answer=old",b"answer=route127")+b"\nversion=127\n"
        row=b"version=64\n"+blob.replace(b"return answer",b"verify(answer)\n            return answer")
        with patch.object(s.route127,"render",return_value=live), patch.object(s.row64,"render",return_value=row):
            text=s.render(blob)
            self.assertEqual(text.count(b"answer=route127"),1)
            self.assertEqual(text.count(b"verify(answer)"),1)
            self.assertTrue(text.endswith(b"version=127\n"))
        with patch.object(s.route127,"render",return_value=live+blob):
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                s.render(blob)

    def test_replay_disagreement(self):
        hashes=["a"*64]*25
        v=list(hashes)
        v[22]="b"*64
        hist=dict(layer=15,rows=[hashes]*5)
        entry=dict(layer=15,native127=[hashes,v],snap=dict(score=hashes,query=hashes),
                   active127=dict(score=hashes,nonfinite=0,lse=dict(nonfinite=0,sha256="c"*64)),
                   shadow126=dict(trials=[dict(lse=dict(sha256="c"*64))]*8))
        ref=dict(native=dict(trial_differences=[{}, {}, {"score":[22]}],broken_links={}),
                 finite=True,unique_scores=1,control={},differences=[dict(live=dict(words=0))]*8)
        with patch.object(c.shadow126,"layer",return_value=ref):
            result=c.call_summary(entry,{},hist)
            self.assertEqual(result["native_repeat_rows"],[22])
            self.assertEqual(result["shadow_score_equal"],8)
            self.assertFalse(result["historical_97"]["kv_verified"])
            self.assertEqual(result["historical_inputs"],{})
            ref["native"]["trial_differences"][-1]={}
            with self.assertRaises(ValueError):
                c.call_summary(entry,{},hist)


if __name__=="__main__":
    unittest.main()

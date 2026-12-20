"""Independent, synthetic CPU exercises for the frozen tree22 experiment."""
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tree22 as tr


def bits(x):
    return (np.asarray(x,dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def independent(tree, ranks):
    """Integer inputs and exact FP64 sums. Round to eight significand bits by scaling."""
    if isinstance(tree,int):
        return ranks[tree].astype(np.float64)
    x = independent(tree[0],ranks) + independent(tree[1],ranks)
    spacing = np.exp2(np.frexp(x)[1] - 8)
    return np.rint(x/spacing)*spacing


def ranks(n,w):
    rng = np.random.default_rng(6922)
    return [rng.integers(-255,256,size=(n,w),dtype=np.int16) for _ in range(4)]


def receipt(x):
    return dict(rows_b64=b64encode(b"".join(sha256(line).digest() for line in x)).decode(),
                digest=sha256(x).hexdigest())


class Frozen(unittest.TestCase):
    def test_numeric(self):
        self.assertEqual(len(set(tr.TREES)),15)
        self.assertEqual(sum(isinstance(t[1],tuple) for t in tr.TREES),3)
        x = ranks(4,5120)
        ref = [tr.unpack(bits(a)) for a in x]
        for tree in tr.TREES:
            np.testing.assert_array_equal(tr.evaluate(tree,ref),bits(independent(tree,x)))
        # Signed zeros, both tie directions and a carry into the next exponent.
        a = np.array([256,258,-256,-258,510,-0.0],dtype=np.float32)
        b = np.array([1,1,-1,-1,1,-0.0],dtype=np.float32)
        np.testing.assert_array_equal(bits(tr.add(a,b)),bits([256,260,-256,-260,512,-0.0]))
        self.assertEqual(tr.add(a,b).view(np.uint32)[-1],0x80000000)

    def test_anchors_and_holdout_permutations(self):
        self.assertEqual(tr.boundaries(7184),
                         (0,3065216,6130432,9195520,12260736,15325952,18391040,
                          21456256,24521472,27586560,30651776,33716992,36782080))
        self.assertEqual(tr.boundaries(7200),tuple(i*3072000 for i in range(13)))
        # Deliberately split real-width rows and cross the block boundary at row 64.
        n = 98
        trees = tr.TREES[:12]
        x = ranks(n,tr.WIDTH)
        for mode in tr.MODES:
            order = tr.ex.row.rows(n,mode)
            moved = [a[order].flatten() for a in x]
            result = np.empty(n*tr.WIDTH,np.uint16)
            cuts = [int(np.ceil(n*tr.WIDTH*j/1536))*128 for j in range(13)]
            for tree,l,r in zip(trees,cuts,cuts[1:]):
                result[l:r] = bits(independent(tree,[a[l:r] for a in moved]))
            reference = result.reshape(n,tr.WIDTH)[np.argsort(order)]
            expected = receipt(reference)
            prediction = tr.predict([bits(a) for a in x],trees,mode)
            self.assertEqual(tr.score(prediction,expected)["different_rows"],0)
            prediction[0,-1] ^= 1
            self.assertEqual(tr.score(prediction,expected)["different_rows"],1)
            bad = dict(expected,digest=sha256(prediction).hexdigest())
            with self.assertRaises(RuntimeError):
                tr.score(prediction,bad)

    def test_calibration_unique(self):
        # Keep all 7200 rows and shrink only the synthetic column count.
        with patch.object(tr,"WIDTH",128):
            x = ranks(7200,128)
            trees = tr.TREES[-12:]
            target = np.concatenate([bits(independent(t,[a[i*600:(i+1)*600] for a in x]))
                                     for i,t in enumerate(trees)])
            selected,report = tr.fit([bits(a) for a in x],target)
            self.assertEqual(selected,trees)
            self.assertEqual(report["unique_zones"],12)
            self.assertEqual(report["ambiguous_zones"],0)
            self.assertEqual(report["unmatched_zones"],0)

    def test_nonunique_and_unmatched_do_not_open_holdout(self):
        inputs = np.zeros((7200,128),np.uint16)
        ref = inputs.copy()
        def load(root,frame,rank,key):
            self.assertEqual(frame["step"],35)
            self.assertIn(key,("o","ar1"))
            return inputs if key == "o" else ref
        fixtures = [{"step":f[0]} for f in tr.FRAMES]
        with patch.object(tr,"WIDTH",128),patch.object(tr,"prepare",return_value=({"pin":tr.PIN},fixtures)), \
             patch.object(tr,"raw",side_effect=load),patch.object(tr,"native") as held:
            report = tr.run(None,None)
            self.assertEqual(report["failure"],"nonunique_tree")
            self.assertEqual(report["calibration"]["ambiguous_zones"],12)
            ref[0,0] = 1
            report = tr.run(None,None)
            self.assertEqual(report["failure"],"no_matching_tree")
            self.assertEqual(report["calibration"]["unmatched_zones"],1)
            self.assertIsNone(report["holdout"])
            self.assertFalse(report["passed"])
            held.assert_not_called()

    def test_holdout_count_and_privacy(self):
        frames = [dict(step=s,layer=l,rows=n) for s,l,n in tr.FRAMES]
        records = [dict(step=f["step"],layer=f["layer"],n=f["rows"],
                        edges={edge:dict(samples=[dict(mode=m,rows_b64="sensitive",n=f["rows"])
                                               for m in tr.MODES]) for _,edge in tr.EDGES})
                   for f in frames]
        def score(bits, sample):
            return dict(rows=sample["n"],different_rows=0,matrix_exact=True)
        with patch.object(tr,"raw"),patch.object(tr,"predict"),patch.object(tr,"score",side_effect=score):
            result = tr.validate(None,frames,records,tr.TREES[:12])
            self.assertEqual((result["cases"],result["rows"]),(31,227392))
            self.assertNotIn("sensitive",json.dumps(result))
            self.assertFalse(any(c["step"] == 35 and c["edge"] == "ar1" and c["mode"] == "identity"
                                 for c in result["by_case"]))
            with self.assertRaises(RuntimeError):
                tr.validate(None,frames,records[:-1],tr.TREES[:12])

    def test_raw_digest_and_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/tr.ex.runner.tw_inputs.PLUGIN/"rank-0"
            folder.mkdir(mode=0o700,parents=True)
            data = np.zeros((2,5120),dtype=np.uint16)
            path = folder/"35-o.bin"
            data.tofile(path)
            path.chmod(0o600)
            meta = dict(step=35,rank=0,layer=2,tensors={"o":dict(shape=[2,5120],
                        sha256=sha256(data).hexdigest())})
            payload = json.dumps(meta).encode()
            (folder/"35.json").write_bytes(payload)
            frame = dict(step=35,layer=2,rows=2,metadata=[sha256(payload).hexdigest()])
            # Permission bits differ on Windows. The production loader requires inherited checks.
            with patch.object(tr.ex.runner.tw_inputs,"private"),patch.object(
                    tr.ex.runner.tw_inputs,"raw",return_value=path):
                np.testing.assert_array_equal(tr.raw(root,frame,0,"o"),data)
                data[1,0] = 1
                data.tofile(path)
                with self.assertRaisesRegex(RuntimeError,"RAW source"):
                    tr.raw(root,frame,0,"o")
                frame["rows"] = 1
                with self.assertRaisesRegex(RuntimeError,"RAW ABI"):
                    tr.raw(root,frame,0,"o")


if __name__ == "__main__":
    unittest.main()

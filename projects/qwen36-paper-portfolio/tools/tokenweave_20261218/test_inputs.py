"""CPU negative controls for mixed-frame replay admission. No real weights."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import tw_inputs as inp


def sample(step=17, rank=0):
    layer = inp.LAYERS[step]
    tensors = {key: dict(shape=shape, fmt=2, sha256="a"*64)
               for key, shape in inp.shapes(7184, layer).items()}
    return dict(rank=rank, logical=rank, physical=rank+2, layer=layer,
                step=step, source="probe", pid=42+rank, graphs=["fx"], errors=[],
                tp="tp:0", reductions=129, pre=[0], q=[7168]+[2]*8,
                starts=[0]*9, env={"HCCL_DETERMINISTIC":"true"}, tensors=tensors)


def describe(meta):
    return inp.describe(meta, meta["step"], meta["rank"], (544, 1, 7168, 8, 16), "probe")


class Inputs(unittest.TestCase):
    def test_layer_geometry(self):
        for step, width in ((17,4096),(35,3584),(48,4096),(55,3584)):
            meta=sample(step)
            self.assertEqual(len(meta["tensors"]),19)
            self.assertEqual(meta["tensors"]["wq"]["shape"],[width,5120])
            self.assertEqual(meta["tensors"]["q"]["shape"],[7184,width])
            self.assertEqual(describe(meta),describe(sample(step, 3)))

    def test_only_shared_checksums_must_agree(self):
        original = describe(sample())
        other = sample(rank=2)
        for key in ("x", "q", "wq", "o", "down", "wup", "wd", "wo", "act", "up"):
            other["tensors"][key]["sha256"]="b"*64
        self.assertEqual(original,describe(other))
        for key in inp.SHARED:
            altered=deepcopy(other)
            altered["tensors"][key]["sha256"]="b"*64
            self.assertNotEqual(original,describe(altered))

    def test_metadata_rejection(self):
        for edit in (dict(physical=5),dict(layer=1),dict(errors=["failed"]),dict(q=[7184]),
                     dict(starts=[]),dict(reductions=127),dict(graphs=[])):
            meta=sample()
            meta.update(edit)
            with self.assertRaises(RuntimeError):
                describe(meta)
        for key in sample()["tensors"]:
            meta=sample()
            meta["tensors"][key]["shape"][0] += 1
            with self.assertRaises(RuntimeError):
                describe(meta)
            del meta["tensors"][key]
            with self.assertRaises(RuntimeError):
                describe(meta)

    def test_truncated_tensor(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            file=folder/"17-wo.bin"
            file.write_bytes(b"xx")
            file.chmod(0o600)
            with self.assertRaises(RuntimeError):
                inp.raw(folder,17,"wo",sample()["tensors"]["wo"])


if __name__=="__main__":
    unittest.main()

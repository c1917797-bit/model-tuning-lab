"""CPU contract tests only. Real numerical evidence comes from TP4 receipts."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import oracle38 as o


class Matrix:
    def __init__(self, shape, fmt):
        self.shape, self.fmt = shape, fmt
        self.device, self.dtype = "npu", "bf16"
        self.ptr = id(self)

    def detach(self):
        return self

    def untyped_storage(self):
        return self

    def data_ptr(self):
        return self.ptr

    def is_contiguous(self):
        return True

    def storage_offset(self):
        return 0


def check(ok, label):
    if not ok:
        raise ValueError(label)


class TestReference(unittest.TestCase):
    def setUp(self):
        env = dict(check=check)
        exec(o.ORACLE, env)
        self.call = env["_nd38"]
        self.b = SimpleNamespace(verify=True, layer=0, nd38=[], t=SimpleNamespace(bfloat16="bf16"))
        self.npu = SimpleNamespace(get_npu_format=lambda x:x.fmt,
                                   npu_format_cast=lambda x,fmt:Matrix(x.shape,fmt))
        mock = patch.dict(sys.modules, torch_npu=self.npu)
        mock.start()
        self.addCleanup(mock.stop)

    def test_all_edges(self):
        plain = 0
        for i in range(63):
            self.b.layer = i
            attention = i in range(2, 63, 4)
            for role, shape in (("o", (5120,1536)), ("up", (8704,5120)),
                                ("q", (3584 if attention else 4096,5120))):
                inactive = role=="q" and attention
                w = Matrix(shape, 2 if inactive else 29)
                r = self.call(self.b, w, role)
                self.assertEqual(r.fmt, 2)
                self.assertEqual(r is w, inactive)
                self.assertEqual(w.fmt, 2 if inactive else 29)
                plain += inactive
        self.assertEqual((plain, len(set(self.b.nd38)), len(self.b.nd38)), (16,173,173))

    def test_alias_denied(self):
        def bad(w, fmt):
            x = Matrix(w.shape,fmt)
            x.ptr = w.ptr
            return x
        self.npu.npu_format_cast = bad
        with self.assertRaisesRegex(ValueError, "storage"):
            self.call(self.b, Matrix((5120,1536),29), "o")
        self.assertFalse(self.b.nd38)

    def test_no_measure_or_wrong_format(self):
        with self.assertRaisesRegex(ValueError, "role"):
            self.call(self.b, Matrix((8704,5120),2), "up")
        self.b.verify = False
        with self.assertRaisesRegex(ValueError, "scope"):
            self.call(self.b, Matrix((8704,5120),29), "up")

    def test_parent_drift(self):
        with self.assertRaisesRegex(ValueError, "live parent"):
            o.plugin(b"other",b"loader")

    def test_output_is_exclusive_and_rechecked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {"tw_live.py":b"plugin",o.MANIFEST:json.dumps(dict(loader38="id")).encode()}
            with patch.object(o,"render",return_value=files):
                out = root/"child"
                r = o.deploy(root/"parent", out, True)
                self.assertFalse(r["verified"])
                self.assertEqual(o.deploy(root/"parent", out, False), r)
                with self.assertRaises(FileExistsError):
                    o.deploy(root/"parent", out, True)
                with self.assertRaises(ValueError):
                    o.deploy(root, out, True)
                (out/"tw_live.py").write_bytes(b"edited")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    o.deploy(root/"parent", out, False)


if __name__ == "__main__":
    unittest.main()

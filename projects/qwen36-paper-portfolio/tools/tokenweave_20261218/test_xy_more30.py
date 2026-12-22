from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xy_more30 import FILE,choices,build


class Swizzle(unittest.TestCase):
    def test_isolated_variants(self):
        src=Path(__file__).with_name(FILE).read_bytes()
        ab=choices(src)
        self.assertEqual(len(set(ab.values())),3)
        for text in ab.values():
            self.assertIn("TILE = (128, 128, 128)",text)
            self.assertIn("GROUP = 4",text)
            self.assertIn("tl.dot(x, tl.trans(wt), acc)",text)
            self.assertIn("mask=good[:, None]",text)
            self.assertIn("boundary_check=(0,)",text) if "make_block_ptr" in text else self.assertIn("other=0.0",text)
        with self.assertRaises(ValueError):
            choices(src+b" ")
        with TemporaryDirectory() as d:
            root=Path(d)/"ab"
            hashes=build(root)
            self.assertEqual(len(set(hashes.values())),3)
            with self.assertRaises(FileExistsError):
                build(root)

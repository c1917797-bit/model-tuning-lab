"""Free packed sampler isolation. The native reader receives no packer."""
import unittest
from unittest.mock import patch
import open28 as m


class Split(unittest.TestCase):
    def test_free_only(self):
        prompt="9"*64
        body=m.render(prompt)
        common=m.f.render(prompt)
        self.assertTrue(body.startswith(common+b"\n"))
        ext={"__file__":"tw_observe.py"}
        native={"__file__":"tw_observe.py"}
        exec(common,native)
        exec(body,ext)
        self.assertNotIn("_PACK28_SRC",native)
        self.assertEqual(m.sha(ext["_PACK28_SRC"]),m.PINS["pack28.py"])
        self.assertIsNot(ext["register"],ext["_before_pack28"])
        self.assertNotIn("pack",ext)

    def test_stale_extension_rejected(self):
        with patch.dict(m.PINS,{"pack28.py":"9"*64}),self.assertRaises(ValueError):
            m.render("b"*64)

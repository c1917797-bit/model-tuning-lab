from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import manifest24 as m


class Inventory(unittest.TestCase):
    def test_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d).resolve()
            owner=base/"owner"
            (owner/"results").mkdir(parents=True)
            rank=owner/"results"/"rank-0.jsonl"
            listing=base/"owner.evidence"
            with patch.object(m,"HERE",base):
                files={owner/"SHA256SUMS",owner/"exit_code",rank}
                for p in files:
                    p.write_bytes(b"test")
                text="".join(m.digest(p)+"  ./"+p.relative_to(owner).as_posix()+"\n"
                             for p in sorted(files))
                listing.write_text(text)
                pin=m.digest(listing)
                self.assertEqual(m.inventory(owner,pin),files)
                with self.assertRaises(ValueError):
                    m.inventory(owner,"0"*64)
                listing.write_text(text+text)
                with self.assertRaises(ValueError):
                    m.inventory(owner,m.digest(listing))
                listing.write_text(text)
                rank.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    m.inventory(owner,pin)
                rank.write_bytes(b"test")
                (owner/"extra").touch()
                with self.assertRaises(ValueError):
                    m.inventory(owner,pin)

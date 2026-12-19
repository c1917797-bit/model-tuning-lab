import tempfile
import unittest
from pathlib import Path

import alt_deploy as alt
import lean_depth
import lean_variant


class Deploy(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"depth6"
            target=Path(tmp)/"alt"
            files=lean_depth.render(alt.HERE,alt.HERE/"tw_lean.py",6,6)
            lean_variant.materialize(src,files,True)
            a=alt.deploy(src,target,True)
            self.assertEqual(a,alt.deploy(src,target,False))
            changed={k for k in files if files[k]!=(target/k).read_bytes()}
            self.assertEqual(changed,{alt.MANIFEST,"tw_live.py","tw_lean.py"})
            with self.assertRaises(FileExistsError):
                alt.deploy(src,target,True)
            (target/"tw_live.py").write_text("wrong")
            with self.assertRaises(ValueError):
                alt.deploy(src,target,False)
            (src/"tw_capture.py").write_text("wrong")
            with self.assertRaises(ValueError):
                alt.render(src)

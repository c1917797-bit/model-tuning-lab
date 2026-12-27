import json
import os
from pathlib import Path
import tempfile
import unittest

import arrival277 as a
from derive278 import render


class Receipt(unittest.TestCase):
    def test_strict_line(self):
        self.assertEqual(a.additions(b"Added request a-0.\nAdded request b-1."),["a-0"])
        for ids,n in ((["A","A"],2),(["A"],2),([],0),([str(i) for i in range(33)],33)):
            with self.assertRaises(ValueError):
                a.packet(ids,n)

    def test_controller(self):
        base=Path(__file__).with_name("control277.py").read_text(encoding="utf-8")
        out=render(base)
        self.assertIn("prior(64,116)",out)
        self.assertIn('["prompts"]==[32]*12+[1]',out)
        self.assertIn('release.workers(*args)',out)
        self.assertNotIn("data,32,",out)
        self.assertIn("import arrival277 as transport",out)
        with self.assertRaises(ValueError):
            render(base.replace("32,122","32,0122"))

    def test_review(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            err=root/"server.stderr"
            out=root/"server.stdout"
            err.touch()
            out.touch()
            def put(file,v):
                file.write_text(json.dumps(v))
            for n,(name,group) in enumerate([("batch-00001",["a","b"]),("retirement-barrier",["c"])]):
                folder=root/name
                folder.mkdir()
                ts=n*100
                put(folder/"REQUEST.json",dict(prompt=[[0]]*len(group)))
                put(folder/"HTTP.json",dict(begin=ts+1,end=ts+4))
                rec=dict(paused=ts,count=len(group),offsets=[out.stat().st_size,0],
                         added=a.packet(group,len(group)),observed=ts+2,resumed=ts+3)
                put(folder/"arrival.json",rec)
                with out.open("ab") as f:
                    for i in group:
                        f.write(b"Added request "+i.encode()+b".\n")
            self.assertEqual(a.review(root)["prompts"],[2,1])
            err.write_bytes(b"Added request extra.\n")
            with self.assertRaisesRegex(ValueError,"all ADDs"):
                a.review(root)
            err.write_bytes(b"")
            put(folder/"arrival.json",dict(rec,resumed=101))
            with self.assertRaisesRegex(ValueError,"clock"):
                a.review(root)
            put(folder/"arrival.json",dict(rec,offsets=[0,0]))
            with self.assertRaisesRegex(ValueError,"replay"):
                a.review(root)

    @unittest.skipUnless(os.name=="posix","Unix permission checks")
    def test_isolation(self):
        import socket
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp).resolve()
            d.chmod(0o700)
            path=d/"api.sock"
            path.touch()
            with self.assertRaisesRegex(ValueError,"local endpoint"):
                a.verify_socket(path)
            path.unlink()
            with socket.socket(socket.AF_UNIX) as sock:
                sock.bind(str(path))
                a.verify_socket(path)
                d.chmod(0o750)
                with self.assertRaisesRegex(ValueError,"private parent"):
                    a.verify_socket(path)


if __name__=="__main__":
    unittest.main()

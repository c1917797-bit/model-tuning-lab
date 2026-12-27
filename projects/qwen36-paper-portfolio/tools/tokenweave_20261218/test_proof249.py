"""Synthetic receipt tests. No vLLM imports, device calls, or live files."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import runpy
import tempfile
import unittest
import zipfile

from proof249 import workers


PLUGIN = Path(__file__).resolve().parents[2]/"plugin/q38_weave"
WHEEL = PLUGIN/"wheels/q38_weave-0.2.1-py3-none-any.whl"


def write(path, *docs):
    path.write_text("".join(json.dumps(d)+"\n" for d in docs))


class Proof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with zipfile.ZipFile(WHEEL) as z:
            cls.files = {n:sha256(z.read(n)).hexdigest() for n in z.namelist() if n.endswith(".py")}
            tree = ast.parse(z.read("q38_weave/vtc22.py"))
            cls.native = ast.literal_eval(next(n for n in tree.body if isinstance(n, ast.Assign)
                                               and n.targets[0].id=="PINS").value)
        p = runpy.run_path(str(PLUGIN/"src/q38_weave/pack38.py"))
        cls.proof = [[edge,role,name,2*p["SHAPES"][role][0]*p["SHAPES"][role][1],True,True,True]
                     for edge,role,name in p["_scope"]("")[0]]
        cls.pin = p["_digest"](cls.proof)

    def fake(self, k):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root = Path(d.name).resolve()
        source = root/"old-tmp"
        archive = root/"saved"
        archive.mkdir(mode=0o700)
        layers = [i for i in range(64) if i%4 != 3]
        log = []
        for i in (3,1,2,0):
            pid = 12340+i
            name = f"q38-weave-abcdefg{i}"
            base = archive/name
            plugin = base/"q38_weave"
            vtc = plugin/"vtc22"
            for path in (base,plugin,vtc):
                path.mkdir(mode=0o700)
            log.append(f"(Worker_TP{i} pid={pid}) q38_weave 0.2.1 max_model_len={1024*k+512} "
                       f"pid={pid} dir={source/name/'q38_weave'}")
            def src(f):
                return self.files["q38_weave/"+f+".py"]
            write(vtc/f"vtc22-{i}.jsonl",
                  dict(event="init",pid=pid,rank=i,physical=i+2,logical=i,mode="measure",
                       native=self.native,sha=src("vtc22")),
                  dict(event="bound",rank=i,layers=layers),
                  dict(event="mixed",rank=i,step=1,failed=[],checked=0,calls=layers,
                       hits=layers[:-1],fallback={"layout":1}))
            write(plugin/f"rank-{i}.jsonl",
                  dict(pid=pid,rank=i,physical=i+2,verify=False,restore="select",buffers=6 if k==32 else 12,
                       source=src("tw_live"),reference=src("tw_stream"),capture=src("tw_capture"),
                       core=src("tw_lean")),dict(step=1,n=7170,k=2304,calls=63))
            if k == 32:
                log.append("weave-stream-workspace 495452160")
            else:
                log.append("weave-post-guard "+json.dumps(dict(pid=pid,probe=945<<20,before=960<<20,
                                                             during=15<<20,released=960<<20)))
                resident = base/"q38_resident38"
                resident.mkdir(mode=0o700)
                write(resident/f"rank-{i}.json",dict(source=src("tw_live"),mode="measure",rank=i,
                      physical=i+2,pid=pid,packer=src("pack38"),tp=4,versions=["0.30.0"]*2,dtype="bfloat16",
                      weights=173,exact_roundtrips=173,restored_storages_released=173,source_storages_released=173,
                      checked_aliases=True,prefix="",proof_sha256=self.pin,proof=self.proof))
        (root/"server.stdout").write_text("\n".join(log)+"\n")
        (root/"server.stderr").write_text("")
        self.root, self.archive = root, archive
        self.call = lambda:workers(root,k,self.files,tmpdir=source,archived=archive)

    def test_archived_without_original_temp(self):
        for k in (32,64):
            self.fake(k)
            before = {p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
            result = self.call()
            self.assertEqual(result["pids"],list(range(12340,12344)))
            self.assertEqual(result["resident"],692 if k==64 else 0)
            self.assertEqual(result["direct_calls"],4*47)
            self.assertEqual(result["ranks"][0]["fallback"],{"layout":1})
            self.assertEqual(result["projection_rows"],[7170])
            self.assertEqual(len(result["markers"]),4 if k==64 else 0)
            self.assertEqual(before,{p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
            json.dumps(result,allow_nan=False)

    def test_ownership_and_profile(self):
        self.fake(64)
        path = self.root/"server.stdout"
        log = path.read_text()
        for old,new in [("old-tmp","elsewhere"),("abcdefg1","abcdefg3"),("Worker_TP3","Worker_TP0"),
                        ("66048","33280"),("pid=12340","pid=12341"),("weave-post-guard","missing")]:
            path.write_text(log.replace(old,new,1))
            with self.subTest(field=old), self.assertRaises(ValueError):
                self.call()

    def test_payload_and_coverage(self):
        self.fake(64)
        base = self.archive/"q38-weave-abcdefg0"
        for path,old,new in [
            (base/"q38_resident38/rank-0.json",'"o",','"d",'),
            (base/"q38_weave/rank-0.jsonl",'"buffers": 12','"buffers": 6'),
            (base/"q38_weave/rank-0.jsonl",self.files["q38_weave/tw_live.py"],"0"*64),
            (base/"q38_weave/vtc22/vtc22-0.jsonl",'"layout"', '"wrong"'),
            (base/"q38_weave/vtc22/vtc22-0.jsonl",self.native["gdn.py"],"0"*64)]:
            data = path.read_text()
            path.write_text(data.replace(old,new,1))
            with self.subTest(field=old), self.assertRaises(ValueError):
                self.call()
            path.write_text(data)

    def test_fallback_only_and_unbound_folder(self):
        self.fake(32)
        rogue = self.archive/"q38-weave-abcd1234"
        rogue.mkdir(mode=0o700)
        with self.assertRaises(ValueError):
            self.call()
        self.fake(32)
        for path in self.archive.rglob("vtc22-*.jsonl"):
            rows = list(map(json.loads,path.read_text().splitlines()))
            rows[2].update(hits=[],fallback={"layout":48})
            write(path,*rows)
        with self.assertRaisesRegex(ValueError,"no VTC hit"):
            self.call()

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace as NS
from unittest.mock import patch
import unittest

import torch
import capture31 as cap
import q32free27
import test_livepages30 as parent


class MemoryFiles:
    O_CREAT=O_WRONLY=O_NOFOLLOW=O_EXCL=1
    path=os.path
    def __init__(self):
        self.items={}
    def open(self,name,flags,mode,dir_fd):
        assert mode==0o600 and name not in self.items
        self.items[name]=NS(digest=hashlib.sha256(),size=0,tail=None)
        return name
    def fdopen(self,name,*args,**kw):
        item=self.items[name]
        def write(buf):
            item.digest.update(buf)
            item.tail=bytes(buf) if name=="manifest.json" else bytes(buf[-32768:])
            item.size+=len(buf)
            return len(buf)
        return NS(fileno=lambda:name,write=write,close=lambda:None)
    def fstat(self,fd):
        return NS(st_mode=0o600)
    def close(self,fd):
        pass


class Capture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads=torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads,threads)
        parent.Live.setUpClass()
        cls.kw=parent.Live.kw
        body=cap.render(q32free27.render("1"*64),"/plan")
        site=ModuleType("mock_site")
        exec(body.replace(b'kw["query"].device.index==rank',b'kw["query"].device.type=="cpu"'),
             site.__dict__)
        cls.site=site

    def fake(self,kw):
        cls=self.site._Capture31
        o=object.__new__(cls)
        o.f=None
        o.dir=5
        o.files={}
        o.stores={}
        o.doc=dict(shapes={k:o.desc(kw[k]) for k in self.site._FIELDS31})
        return o

    def test_synthetic_streamed_slots(self):
        sink=MemoryFiles()
        obj=self.fake(self.kw)
        npu=NS(current_stream=lambda:1,current_device=lambda:1)
        y=torch.zeros_like(self.kw["query"])
        with patch.object(torch,"npu",npu,create=True), \
             patch.object(torch.distributed,"get_rank",return_value=1), \
             patch.object(torch.distributed,"get_world_size",return_value=4), \
             patch.dict(sys.modules,{"tw_capture":NS(physical=lambda n:n+2)}), \
             patch.object(self.site,"os",sink),patch.object(self.site,"_Capture31",return_value=obj) as mock:
            self.kw["key"][-1,127].fill_(float("nan"))
            try:
                entry=self.site._enter31(torch,self.kw,3)
                _,post=self.site._exit31(torch,self.kw,(y,),3,entry)
            finally:
                self.kw["key"][-1,127].zero_()
            self.assertEqual(mock.call_count,1)
        b=post["pre"]["batch31"]
        self.assertEqual(len(sink.items),31)
        self.assertEqual(b["capture31"],sink.items["manifest.json"].digest.hexdigest())
        doc=json.loads(sink.items["manifest.json"].tail)
        self.assertEqual(len(doc["files"]),30)
        for name,info in doc["files"].items():
            self.assertEqual(info,dict(size=sink.items[name].size,sha256=sink.items[name].digest.hexdigest()))
        for i,s in enumerate(b["slots"]):
            for prefix in ("k","v"):
                f=sink.items[f"{prefix}{i:02d}.bin"]
                self.assertEqual(f.size,260*128*512)
                self.assertEqual(f.tail,bytes((260*128-s["n"])*512))
        self.assertEqual(doc["shapes"]["key"]["storage"],doc["shapes"]["value"]["storage"])
        self.assertEqual(doc["shapes"]["key"]["stride"],[65536,256,1])
        self.assertEqual(doc["shapes"]["value"]["offset"],32768)
        self.assertEqual(sink.items["mask.bin"].digest.hexdigest(),b["mask"])
        self.assertEqual(sink.items["score.bin"].size,25*6*512)
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            obj.put("q.bin",b"again")

    def test_only_layer_three(self):
        base=cap.stream.render(q32free27.render("1"*64))
        body=cap.render(q32free27.render("1"*64),"/plan")
        self.assertEqual(body.count(b"cap=_Capture31(t,kw) if layer==3 else None"),1)
        # Capture hoists the existing Q transfer out of _pair29; that helper
        # now sees a CPU tensor. The other branch remains unchanged.
        self.assertEqual(body.count(b".cpu()"),base.count(b".cpu()")+1)
        self.assertIn(b'host=q.detach().cpu().contiguous()\n        cap.put("q.bin",host.view(t.int16).numpy())\n        queries=_pair29(t,host)\n    else:\n        queries=_pair29(t,q.detach())',body)
        for marker in (b"result=op(*args,**kwargs)",b".synchronize("):
            self.assertEqual(body.count(marker),base.count(marker))

    @unittest.skipUnless(sys.platform=="linux","Linux owner and no-follow descriptors")
    def test_secure_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            owner=root/"tw29-capturea31.Abcd1234"
            role=owner/"Aobs"
            trace=role/"q38_observe"
            for p in (owner,role,trace,role/"site"):
                p.mkdir(mode=0o700)
            source=role/"site"/"tw_observe.py"
            source.write_bytes(b"fixture")
            plan=dict(arm="Aobs",plugin_env={"Q38_OBSERVE":str(trace)},
                      plugin_hashes={"tw_observe.py":cap.digest(source)})
            (role/"ENTRY_PLAN.json").write_text(json.dumps(plan))
            with patch.dict(os.environ,{"Q38_OBSERVE":str(trace),"QWEN_RUN_EVIDENCE":str(owner)}), \
                 patch.object(self.site,"_CAPROOT31",str(root)), \
                 patch.object(self.site,"__file__",str(source),create=True), \
                 patch.object(torch,"npu",NS(current_device=lambda:1),create=True), \
                 patch.object(torch.distributed,"get_rank",return_value=1), \
                 patch.object(torch.distributed,"get_world_size",return_value=4), \
                 patch.dict(sys.modules,{"tw_capture":NS(physical=lambda n:n+2,sha=cap.digest)}), \
                 patch("shutil.disk_usage",return_value=NS(free=8<<30)):
                with patch.dict(os.environ,{"QWEN_RUN_EVIDENCE":str(root)}):
                    with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                        self.site._Capture31(torch,self.kw)
                obj=self.site._Capture31(torch,self.kw)
                obj.put("q.bin",b"synthetic")
                del obj
                out=role/"private31-r1"
                self.assertEqual(out.stat().st_mode&0o777,0o700)
                self.assertEqual((out/"q.bin").stat().st_mode&0o777,0o600)
                with self.assertRaises(FileExistsError):
                    self.site._Capture31(torch,self.kw)


if __name__=="__main__":
    unittest.main()

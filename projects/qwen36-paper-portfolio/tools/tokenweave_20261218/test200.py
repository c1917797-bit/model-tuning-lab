"""Exercise standby gates without importing the live job or touching devices."""
import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import review200 as review
from q64_audit import check,read


class Standby(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        src=ast.parse(Path(__file__).with_name("fill200.py").read_text(encoding="utf-8"))
        subset=[s for s in src.body if (isinstance(s,ast.FunctionDef) and s.name in ("clean_end","tag"))
                or (isinstance(s,ast.Assign) and getattr(s.targets[0],"id","")=="PINS")]
        env=dict(need=check,MAIN=self.root,q=review,batch=hashlib)
        exec(compile(ast.Module(body=subset,type_ignores=[]),"fill200.py","exec"),env)
        self.clean=env["clean_end"]
        self.tag=env["tag"]
        self.result=dict(accepted=False,profiles=[dict(profile=k,covered=14042,
            builds=[dict(count=896),dict(count=13146,frozen=dict(lost=[9134] if k==32 else []))])
            for k in (32,64)])
        self.save("coverage",self.result)
        self.save("terminal",dict(accepted=False,reason="catalog-complete-rejected"))

    def save(self,name,body):
        (self.root/(name+".json")).write_text(json.dumps(body),encoding="utf-8")

    def test_strict_scope(self):
        self.assertEqual(self.tag(32,13,"B"),"tw200-q32-013b")
        for args in [(32,13,"A"),(64,20,"B"),(16,14,"B")]:
            with self.assertRaises(ValueError):
                self.tag(*args)

    def test_no_retry_after_failure(self):
        self.assertEqual(self.clean(),review.digest(self.root/"coverage.json"))
        self.save("failure",{})
        with self.assertRaises(ValueError):
            self.clean()

    def test_incomplete(self):
        self.result["profiles"][1]["covered"]=14041
        self.save("coverage",self.result)
        with self.assertRaises(ValueError):
            self.clean()

    def test_refuse_lost_rejection(self):
        self.result["profiles"][0]["builds"][1]["frozen"]["lost"]=[]
        self.save("coverage",self.result)
        with self.assertRaises(ValueError):
            self.clean()

    def test_wrong_job(self):
        with self.assertRaises(ValueError):
            review.p.extract_supplement(self.root,self.root,32,13,
                dict(wheel=review.p.WHEEL,release=review.p.KEY))


if __name__=="__main__":
    unittest.main()

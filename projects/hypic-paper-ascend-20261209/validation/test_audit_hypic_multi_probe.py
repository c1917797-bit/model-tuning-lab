"""Exercise run -> score -> receipt audit with synthetic local inputs and no network."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import itertools
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import audit_hypic_multi_probe as audit
import hypic_multi_probe as probe
from prefix_quality import encode, save, sha


SELECTED = {6,9,13,15,18,19,27,30,39,41,46,47,55,66,77,83,88,95,101,107,117,118}
CODE = b"synthetic-worker"


class Tokenizer:
    @classmethod
    def from_file(cls, _):
        return cls()

    def no_truncation(self):
        pass

    def no_padding(self):
        pass

    def encode(self, text, add_special_tokens):
        if "Sample-" in text:
            index = int(re.search(r"Sample-(\d+)",text)[1])
            ids = [index+1]*(500 if index in SELECTED else 16385)
        else:
            words = re.findall(r"\n|\w+|[^\s\w]",text)
            ids = [int(sha(w.encode())[:6],16) for w in words]
        return SimpleNamespace(ids=ids)


class StubHTTP:
    serials = itertools.count()
    status = 200

    def __init__(self,host,port,timeout):
        if host!="127.0.0.1" or not port or timeout<=0:
            raise ValueError("non-local HTTP request")

    def request(self,method,endpoint,raw,headers):
        if method!="POST" or endpoint!="/v1/completions" or headers.get("Content-Type")!="application/json":
            raise ValueError("unexpected client request")
        q = json.loads(raw)
        warm = q["max_tokens"]==1
        ids = [2] if warm else [5,7]
        self.raw = encode(dict(id=f"cmpl-{next(self.serials):016x}",
                               usage=dict(prompt_tokens=len(q["prompt"]),completion_tokens=len(ids)),
                               choices=[dict(token_ids=ids,text="A",finish_reason="length" if warm else "stop")]))

    def getresponse(self):
        return self

    def read(self):
        return self.raw

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self,*args):
        pass


def make_stage(path, wheel, arm):
    path.mkdir()
    manifest = path/"manifest.json"
    save(manifest,dict(prompts=[[100]*32768]))
    cases = [dict(index=i,reference="A") for i in range(127)]
    requests = [encode(dict(messages=[dict(content=f"Sample-{i} (D) Let’s think step by step.")]))
                for i in range(127)]
    target = path/"probe"
    args = ["hypic_multi_probe.py","run","--url","http://127.0.0.1:8080","--model","m",
            "--data","placeholder","--ensemble","placeholder","--manifest",str(manifest),
            "--tokenizer",str(manifest),"--output",str(target)]
    with (patch.dict(sys.modules,{"tokenizers":SimpleNamespace(Tokenizer=Tokenizer)}),
          patch.object(probe,"prepare",return_value=(dict(cases=cases),None,requests)),
          patch.object(probe,"HTTPConnection",StubHTTP),patch.object(sys,"argv",args),
          redirect_stderr(io.StringIO()) as err,redirect_stdout(io.StringIO()) as out):
        probe.main()
    cfg = audit.read(target/"config.json")
    plugins = "ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model"
    cmd = ["vllm","serve","q","--host","127.0.0.1","--port","8000" if arm=="A" else "8100",
           "--served-model-name","m","--dtype","bfloat16","--tensor-parallel-size","4",
           "--mamba-cache-mode","none","--mamba-ssm-cache-dtype","float32","--async-scheduling",
           "--enable-chunked-prefill","--no-enable-prefix-caching"]
    if arm=="B":
        cmd.append("--enable-hypic")
        plugins += ",hypic_prefix"
    save(path/"launch.json",dict(arm=arm,cmd=cmd,plugin_list=plugins,base_env="same",
                                 manifest=cfg["manifest_sha256"],client=cfg["client_sha256"],
                                 launcher="launcher",wheel=sha(wheel.read_bytes()) if arm=="B" else None))
    save(path/"pid.json",dict(pid=1,start_ticks="10"))
    save(path/"cleanup.json",dict(pid=1,server_exit=0))
    (path/"exit_code").write_text("0\n")
    return json.loads(out.getvalue()),err.getvalue()


def trace(details):
    # Reverse admissions inside the choice and mixed groups. Deliberately
    # aggregate the two mixed slots into one step, unlike the serial waves.
    order = [0,*range(22,0,-1),*range(23,32),35,34,33,32]
    by_index = {r["index"]:r for r in details}
    slots = [0]*23+[None,1,1,0,1,0,1,0,0,1,0,1,0]
    epochs = [1]*23+[None,2,2,3,2,4,2,5,5,2,5,2,5]
    records, worker, restored = [], [], set()
    grouped = {}
    for step, idx in enumerate(order):
        row = by_index[idx]
        s,e,n = slots[idx],epochs[idx],row["prefix_tokens"]
        key = dict(slot=s,epoch=e,tokens=n,prefix=row["prefix_sha"])
        rid = row["response_id"]+"-0-0000cafe"
        ticket = sha(rid.encode())
        mode = row["expected_mode"]
        records.append(dict(step=min(step,32),slot=s,epoch=e,prefix_tokens=n,prefix_sha=key["prefix"],
                            num_scheduled_tokens=n if mode=="cold" else 2,
                            num_computed_tokens=n if mode=="hot" else 0,
                            mode=mode,request_id=rid))
        if mode=="cold":
            worker.append(dict(key,event="publish",request=ticket,nbytes=100))
        if mode=="hot":
            if e not in restored:
                worker.append(dict(key,event="readback",request=ticket,checked=128))
                restored.add(e)
            if (min(step,32),e) not in grouped:
                event = dict(key,event="restore",requests=[],kv=16,recurrent=48,conv=48,
                             kv_writer="reshape_and_cache")
                grouped[min(step,32),e] = event
                worker.append(event)
            grouped[min(step,32),e]["requests"].append(ticket)
    return records,worker


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.a,cls.b,cls.wheel = [Path(temp.name)/name for name in ("A","B","test.whl")]
        with ZipFile(cls.wheel,"w") as whl:
            whl.writestr("hypic_prefix/boundary.py",CODE)
        cls.progress = [make_stage(p,cls.wheel,arm) for p,arm in [(cls.a,"A"),(cls.b,"B")]]
        cls.rows = audit.lines(cls.b/"probe"/"details.jsonl")
        cls.scheduler,events = trace(cls.rows)
        cls.base = cls.b/"prefix"
        cls.base.mkdir()
        (cls.base/"scheduler.jsonl").write_bytes(b"".join(encode(r)+b"\n" for r in cls.scheduler))
        cls.logs = []
        for rank in range(4):
            (cls.base/"tickets"/str(rank)).mkdir(parents=True)
            for slot,epoch in enumerate([5,2]):
                (cls.base/f"slot-{slot}-rank-{rank}.ready").write_text(str(epoch))
            first = dict(event="init",rank=rank,pid=200+rank,physical=5-rank,logical=rank,
                         code=sha(CODE),graph="FULL_DECODE_ONLY",world_size=4)
            log = [first]+[dict(e,rank=rank) for e in events]
            (cls.base/f"worker-{rank}.jsonl").write_bytes(b"".join(encode(r)+b"\n" for r in log))
            cls.logs.append(log)

    def test_run_score_verify(self):
        for result,progress in self.progress:
            self.assertIn("warmup 1",progress)
            self.assertIn("mixed 36",progress)
            self.assertEqual(result["choice"]["correct"],22)
            self.assertEqual(result["retrieval"]["n"],12)
        report = audit.verify(self.a,self.b,self.wheel)
        self.assertEqual(report["routing"]["counts"],dict(cold=5,hot=30,native=1))
        self.assertEqual(report["routing"]["reused_input_tokens"],405504)
        self.assertEqual(report["score"]["worker_hits"],30)
        self.assertEqual(report["score"]["groups"]["retrieval"]["ids_and_finish_equal"],12)
        self.assertEqual([x["readback_epochs"] for x in report["ranks"]],[[1,2,5]]*4)
        self.assertEqual(len(report["routing"]["evictions"]),3)

    def test_scheduler_integrity(self):
        for i,k,v in [(23,"slot",0),(26,"slot",1),(30,"epoch",2),(31,"epoch",3),
                      (31,"request_id","cmpl-unrelated-0-feedaabb"),(3,"mode","native"),
                      (3,"num_computed_tokens",0),(25,"prefix_sha","f"*64),(10,"step",1)]:
            records = deepcopy(self.scheduler)
            records[i][k] = v
            with self.subTest(i=i,k=k),self.assertRaises(ValueError):
                audit.replay(self.rows,records)

    def test_worker_integrity(self):
        _,cold,hot,_ = audit.replay(self.rows,self.scheduler)
        for event,key,value in [("init","code","wrong"),("publish","epoch",99),("restore","requests",[]),
                                ("readback","checked",127),("restore","kv_writer","test_oracle")]:
            log = deepcopy(self.logs[1])
            next(row for row in log if row["event"]==event)[key] = value
            with self.subTest(event=event,key=key),self.assertRaises(ValueError):
                audit.check_worker(log,1,sha(CODE),cold,hot)
        with self.assertRaises(ValueError):
            audit.check_worker(self.logs[1][:-1],1,sha(CODE),cold,hot)

    def test_tickets_and_generations(self):
        ticket = self.base/"tickets"/"0"/"forgotten"
        ticket.write_text("stale")
        try:
            with self.assertRaises(ValueError):
                audit.verify(self.a,self.b,self.wheel)
        finally:
            ticket.unlink()
        ready = self.base/"slot-0-rank-3.ready"
        ready.write_text("3")
        try:
            with self.assertRaises(ValueError):
                audit.verify(self.a,self.b,self.wheel)
        finally:
            ready.write_text("5")

    def test_service_equivalence(self):
        wheel_digest = sha(self.wheel.read_bytes())
        for filename,key,value in [("launch.json","base_env","other"),("launch.json","wheel","wrong"),
                                   ("cleanup.json","server_exit",1)]:
            p = self.b/filename
            original = p.read_bytes()
            p.write_bytes(encode(dict(json.loads(original),**{key:value})))
            try:
                with self.assertRaises(ValueError):
                    audit.check_launch(self.a,self.b,wheel_digest)
            finally:
                p.write_bytes(original)


if __name__=="__main__":
    unittest.main()

"""Synthetic paired LongBench HTTP, scheduler and worker receipts, with no accelerator."""
from copy import deepcopy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import audit_hypic_auto_quality as audit
from prefix_quality import encode, parse, phases, prepare, save, sha, summarize
from test_prefix_quality import sample


def write_log(path, rows):
    path.write_bytes(b"".join(encode(r)+b"\n" for r in rows))


def server(path, cfg, wheel, fixture):
    path.mkdir()
    cmd = ["vllm","serve","q","--host","127.0.0.1","--port","8080","--max-model-len","40960",
           "--max-num-seqs","32","--tensor-parallel-size","4","--dtype","bfloat16",
           "--mamba-cache-mode","none","--async-scheduling","--no-enable-prefix-caching",
           "--enable-chunked-prefill","--compilation-config",
           json.dumps(dict(mode=3,cudagraph_mode="FULL_DECODE_ONLY"))]
    plugins = "ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model"
    if path.name=="B":
        cmd.append("--enable-hypic")
        plugins += ",hypic_prefix"
    save(path/"launch.json",dict(arm=path.name,cmd=cmd,plugin_list=plugins,launcher=path.name,
                                 client=cfg["client_sha256"],wheel=wheel,inputs=fixture,
                                 data=cfg["data_sha256"],ensemble=cfg["ensemble_sha256"]))
    save(path/"pid.json",dict(pid=3,start_ticks=7))
    save(path/"cleanup.json",dict(pid=3,server_exit=0))
    (path/"exit_code").write_text("0")
    (path/"server.stdout").write_text("Graph capturing finished 'async_scheduling': True "
                                      "'enable_prefix_caching': False")


def chat(path, config, raw):
    root = path/"quality"
    root.mkdir()
    save(root/"config.json",dict(config,url="http://127.0.0.1:8080"))
    (root/"ensemble.json").write_bytes(raw)
    summary = {}
    base,extra = divmod(2967281,127)
    response_ids = []
    for phase in phases(3):
        folder = root/phase
        folder.mkdir()
        rows = []
        for i,c in enumerate(config["cases"][:2 if phase=="smoke" else 127]):
            rid = f"chatcmpl-{path.name}-{len(response_ids)}"
            response_ids.append(rid)
            truncated = i==1
            reply = encode(dict(id=rid,usage=dict(prompt_tokens=base+int(i<extra),
                                                  completion_tokens=1024 if truncated else 4),
                                choices=[dict(message=dict(content="The correct answer is (A)"),
                                              finish_reason="length" if truncated else "stop")]))
            (folder/f"{i:03d}.body").write_bytes(reply)
            rows.append(dict(parse(c,reply,200,None),start_ns=1,end_ns=2))
        summary[phase] = summarize(rows)
        write_log(folder/"details.jsonl",rows[::-1])
    save(root/"summary.json",summary)
    return response_ids


def trial(path, fixture):
    folder = path/"challenge"
    folder.mkdir()
    save(path/"challenge-exit.json",dict(code=0))
    rows = []
    response_ids = []
    for i in range(-1,8):
        rid = f"cmpl-{path.name}-{i+1}"
        response_ids.append(rid)
        ids = [1] if i<0 else [1,2,3]
        if i==0 and path.name=="B":
            ids[1] = 4
        text = "The correct answer is (A)"
        raw = dict(id=rid,usage=dict(prompt_tokens=32768,completion_tokens=len(ids)),
                   choices=[dict(text=text,token_ids=ids,finish_reason="stop")])
        save(folder/f"{i}.body", raw)
        if i>=0:
            req = dict(model="qwen38-27b",prompt=fixture["rows"][i]["prompt"],max_tokens=1024,
                       seed=0,temperature=0,stream=False,ignore_eos=False,return_token_ids=True)
            rows.append(dict(index=i,response_id=rid,request_sha256=sha(encode(req)),ids=ids,finish="stop",
                             prediction="A",correct=True,text_sha256=sha(text.encode()),completion_tokens=3))
    save(folder/"results.json",rows)
    return response_ids


def receipts(base, natural, challenge):
    base.mkdir()
    sched, events = [], []
    k0 = dict(slot=0,epoch=1,prefix="0"*64,tokens=4096)
    k1 = dict(slot=1,epoch=2,prefix="1"*64,tokens=2048)
    k2 = dict(slot=1,epoch=3,prefix="2"*64,tokens=8192)
    k3 = dict(slot=1,epoch=4,prefix=sha(struct.pack("<16384I",*([55]*16384))),tokens=16384)

    def add(i,step,mode,key=None,stress=False):
        rid = (challenge[i]+"-0" if stress else natural[i])+"-bbccddff"
        key = key or dict(slot=None,epoch=None,prefix=None,tokens=0)
        sched.append(dict(step=step,request_id=rid,mode=mode,slot=key["slot"],epoch=key["epoch"],
                          prefix_sha=key["prefix"],prefix_tokens=key["tokens"],
                          num_computed_tokens=key["tokens"] if mode=="hot" else 0,
                          num_scheduled_tokens=key["tokens"] if mode=="cold" else 8))
        return sha(rid.encode())

    def publish(key, request):
        events.append(dict(key,event="publish",request=request,nbytes=500))

    def restore(key, requests):
        events.append(dict(key,event="readback",request=requests[0],checked=128))
        events.append(dict(key,event="restore",requests=requests,kv_writer="reshape_and_cache",
                           kv=16,recurrent=48,conv=48))

    publish(k0,add(0,0,"cold",k0))
    publish(k1,add(1,0,"cold",k1))
    # A cold admission precedes a hot admission in the same step. Real
    # workers restore before forward and publish only after forward.
    pending = add(3,1,"cold",k2)
    restore(k0,[add(2,1,"hot",k0)])
    publish(k2,pending)
    for i in range(4,len(natural)):
        add(i,i,"native")
    count = len(events)+1
    publish(k3,add(0,500,"cold",k3,True))
    restore(k3,[add(i,501,"hot",k3,True) for i in range(1,9)])
    before, after = {}, {}

    def seal(name, rows, limit):
        write_log(base/name,rows)
        data = (base/name).read_bytes()
        before[name] = dict(lines=limit,sha256=sha(b"".join(data.splitlines(True)[:limit])))
        after[name] = dict(lines=len(rows),sha256=sha(data))

    seal("scheduler.jsonl",sched,383)
    for rank in range(4):
        (base/"tickets"/str(rank)).mkdir(parents=True)
        for slot, epoch in enumerate((1,4)):
            (base/f"slot-{slot}-rank-{rank}.ready").write_text(str(epoch))
        init = dict(event="init",rank=rank,pid=100+rank,physical=rank+2,world_size=4,
                    code=sha(b"fake"),graph="FULL_DECODE_ONLY")
        seal(f"worker-{rank}.jsonl",[init]+[dict(r,rank=rank) for r in events],count)
    save(base.parent/"natural-events.json",before)
    save(base.parent/"challenge-events.json",after)


class DynamicQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.a,cls.b,cls.wheel,cls.active = [root/k for k in ("A","B","fake.whl","active.json")]
        with ZipFile(cls.wheel,"w") as whl:
            whl.writestr("hypic_prefix/boundary.py",b"fake")
            whl.writestr("test.dist-info/METADATA","Version: 0.2.0.dev1\n")
        warm = [55]*32768
        fixture = dict(warm=warm,rows=[dict(index=i,prompt=warm[:-1]+[i],reference="A") for i in range(8)])
        save(cls.active,fixture)
        data, plan = root/"data.json",root/"127.json"
        save(data,[sample(i) for i in range(127)])
        keys = [f"id-{i}" for i in range(127)]
        save(plan,dict(union_ids=keys,candidates=[dict(ids=keys,chat_tokens=2967281)]))
        config,raw,_ = prepare(data,plan,"qwen38-27b",16,3)
        for path in (cls.a,cls.b):
            server(path,config,None if path==cls.a else sha(cls.wheel.read_bytes()),sha(cls.active.read_bytes()))
            ordinary = chat(path,config,raw)
            stress = trial(path,fixture)
        receipts(cls.b/"prefix",ordinary,stress)

    def test_paired_392(self):
        with patch.object(audit,"ACTIVE_SHA",sha(self.active.read_bytes())):
            result = audit.verify(self.a,self.b,self.wheel,self.active)
        self.assertEqual(result["natural"]["measured"]["n"],381)
        self.assertEqual(result["natural"]["measured"]["hot"],1)
        self.assertEqual(result["natural"]["paired"]["B"]["truncated"],3)
        self.assertEqual(result["challenge"]["measured"]["hot"],8)
        self.assertEqual(result["challenge"]["trials"][0]["first_difference"],2)
        self.assertEqual(result["eviction_count"],2)
        self.assertTrue(all(r["natural"]["readback"]==1 for r in result["ranks"]))

    def test_no_hits(self):
        row = dict(sample_id="x",prompt_tokens=2048)
        rec = dict(step=0,request_id="x",mode="native",slot=None,epoch=None,prefix_tokens=0,
                   prefix_sha=None,num_computed_tokens=0,num_scheduled_tokens=2048)
        self.assertEqual(audit.Replay().phase([(rec,row)]),[])
        self.assertEqual(audit.coverage([row])["hot"],0)
        self.assertIsNone(audit.outcomes([])["relative_loss_pct"])

    def test_bad_log_and_seal(self):
        records = audit.sealed(self.b)
        sched = records["scheduler.jsonl"][0]
        rows = [dict(sample_id=i,prompt_tokens=23000) for i in range(len(sched))]
        for index,key,value in [(3,"epoch",2),(2,"slot",0),(4,"prefix_sha","x"),(3,"num_computed_tokens",0)]:
            edited = deepcopy(sched)
            edited[index][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                audit.Replay().phase(list(zip(edited,rows)))
        plan = audit.Replay().phase(list(zip(sched,rows)))
        rank = records["worker-1.jsonl"][0][1:]
        audit.check_events(plan,rank,1)
        for event,key,value in [("restore","requests",[]),("readback","checked",0),("publish","epoch",99)]:
            edited = deepcopy(rank)
            next(r for r in edited if r["event"]==event)[key] = value
            with self.subTest(event=event),self.assertRaises(ValueError):
                audit.check_events(plan,edited,1)
        stamp = self.b/"natural-events.json"
        changed = audit.read(stamp)
        changed["scheduler.jsonl"]["lines"] -= 1
        with patch.object(audit,"read",side_effect=lambda p:changed if p==stamp else json.loads(p.read_bytes())):
            with self.assertRaises(ValueError):
                audit.sealed(self.b)

    def test_response_identity(self):
        rows = [dict(response_id="c"),dict(response_id="b")]
        with self.assertRaises(ValueError):
            audit.match_ids(rows,[dict(request_id="c-ccffeeff")]*2)
        with self.assertRaises(ValueError):
            audit.match_ids(rows,[dict(request_id="c-ccffeeff"),dict(request_id="b-ccffeeff")],True)
        self.assertEqual(audit.first_difference([1,2],[1,2,3]),3)
        self.assertIsNone(audit.first_difference([1],[1]))


if __name__=="__main__":
    unittest.main()

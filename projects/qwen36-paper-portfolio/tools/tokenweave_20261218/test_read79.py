"""CPU-only synthetic S79 receipts. No accelerator, model or captured data."""
import json
from math import prod
from pathlib import Path
import tempfile
import unittest

import observe79
import read79 as r


def emit(p,records):
    p.write_bytes(b"".join(json.dumps(x,separators=(",",":")).encode()+b"\n" for x in records))


def stream():
    # Simulate complete prompt and committed positions, with two unequal
    # warmups and one real width-one/width-two transition in FULL (ignored).
    done = [0]*34
    cursor = [0]+[16128]*33
    keys = [r.sha(f"case {i}".encode()) for i in range(34)]
    def step(pairs,mode="NONE"):
        rows, results = [],[]
        for i,width in pairs:
            start = cursor[i]
            draft = int(start>=32768 and width==2)
            rows.append([keys[i],start,width,draft])
            got = 1+draft
            results.append([got])
            if start<32768:
                cursor[i] += width
            if cursor[i]>=32768:
                done[i] = min(512,done[i]+got)
                cursor[i] = 32768+done[i]-1
        return rows,results,mode
    def prompt(i):
        while cursor[i]<32768:
            yield step([(i,min(8064,32768-cursor[i]))])
    for i in range(3):
        yield from prompt(i)
        if i<2:
            while done[i]<512:
                yield step([(i,2)],"FULL")
    for _ in range(40):
        yield step([(2,2),(3,257)])
    yield step([(2,2),(3,6360)])
    for i in range(11):
        yield step([(2,2),(3,1)],"FULL" if i==0 else "NONE")
    for i in range(4,34):
        yield from prompt(i)
    while min(done)<512:
        yield step([(i,2) for i in range(34) if done[i]<512],"FULL")


def record(rows,mode,i):
    seq,idx = [],1
    for _,p,q,_ in rows:
        size = 2 if p>=32768 and q==2 else 1
        seq.append([list(range(idx,idx+size)),int(size==2)])
        idx += size
    n,s = sum(x[2] for x in rows),idx-1
    sizes = dict(k=n*512,v=n*512,ssm=s*786432,conv=(s+2*len(rows))*5120)
    states = [[j,k,sizes[k],r.sha(b"state")] for j in range(64)
              for k in (("k","v") if j%4==3 else ("ssm","conv"))]
    return dict(step=i,layout=r.sha(json.dumps([row[:3] for row in rows],separators=(",",":")).encode()),
                mode=mode,replay=int(mode=="FULL"),sequence=seq,states=states,
                page=128,slots=r.sha(b"slots"),channels=2560,shared_bases=0,
                metadata_groups=[int(j%4==3) for j in range(64)],active_bytes=sum(x[2] for x in states))


def capture(folder,i,slot,n):
    sub = folder/f"s{i}-f{slot}"
    sub.mkdir(mode=0o700)
    doc = dict(scale=128**-.5,cu=[0,n],keep=None,
               chunks=[x for j in range((n+63)//64) for x in (0,j)])
    for key, shape in r.shapes(n,1).items():
        fp32 = key in ("g","initial_state","last")
        size = prod(shape)*(4 if fp32 else 2)
        with (sub/(key+".bin")).open("xb") as file:
            file.truncate(size)
        doc[key] = dict(dtype="torch.float32" if fp32 else "torch.bfloat16",shape=shape,
                        stride=[prod(shape[j+1:]) for j in range(len(shape))],
                        bytes=size,sha256=r.sha(bytes(size)))
    blob = (json.dumps(doc,sort_keys=True)+"\n").encode()
    (sub/"meta.json").write_bytes(blob)
    return dict(name=sub.name,sha256=r.sha(blob))


def fixture(owner):
    root = owner/"Bobs"
    for name in ("q38_observe","q38_cache41","site"):
        (root/name).mkdir(parents=True)
    (owner/"exit_code").write_bytes(b"0\n")
    (owner/"SHA256SUMS").write_bytes((r.sha(b"0\n")+"  ./exit_code\n").encode())
    data = Path(__file__).with_name("cache41_probe.py").read_bytes()
    base = data.replace(b"65536",b"32768").replace(b"# Q64 diagnostics only.",b"# Q32 diagnostics only.")
    source = b"# synthetic observer\n"+observe79.render(base)
    (root/"site"/"tw_observe.py").write_bytes(source)
    entry = dict(arm="Bobs",diagnostic_only=True,formal_comparison=False,simultaneous=True,
                 schedule="free",free_admission=True,plugin_hashes={"tw_observe.py":r.sha(source)},
                 plugin_env=dict(Q38_OBSERVE_LENGTH="32768",Q38_WEAVE_MODE="measure",
                                 Q38_WEAVE_DIR="yes",Q38_OBSERVE="yes"),
                 sources41={"cache41_probe.py":r.PARENT},
                 sources42={"observe79.py":r.file_sha(Path(observe79.__file__)),
                            "state79.py":r.file_sha(Path(__file__).with_name("state79.py"))})
    (root/"ENTRY_PLAN.json").write_bytes(json.dumps(entry).encode())
    frames = list(stream())
    records = [record(rows,mode,i) for i,(rows,results,mode) in enumerate(frames,1)]
    for rank in range(4):
        folder = root/f"private79-r{rank}"
        folder.mkdir(mode=0o700)
        head = dict(rank=rank,logical=rank,physical=rank+2,length=32768,pid=123+rank,source=r.sha(source))
        emit(root/"q38_cache41"/f"rank-{rank}.jsonl",[dict(head,schema=41,candidate=True)]+records)
        emit(root/"q38_observe"/f"sample-{rank}.jsonl",[head]+[
            dict(rank=rank,step=i,rows=rows,results=None if rank else results)
            for i,(rows,results,_) in enumerate(frames,1)])
        events = []
        mixed = tail = 0
        for i,(rows,_,mode) in enumerate(frames,1):
            widths = [x[2] for x in rows]
            if widths==[2,257]:
                mixed += 1
                if mixed not in (8,40):
                    continue
                group,occ,n = "mixed",mixed,257
            elif widths==[2,1] and mode=="NONE":
                tail += 1
                group,occ,n = "tail",tail,1
            else:
                continue
            calls = 0 if group=="tail" and occ in (1,2,9) else 48
            events.append(dict(step=i,rank=rank,pid=head["pid"],group=group,occurrence=occ,
                layout=records[i-1]["layout"],widths=widths,queries=[n]*calls,
                saved=[capture(folder,i,s,n) for s in range(4)] if group=="mixed" else [],
                forward_us=1000-rank*50,us=[1+rank]*calls))
        emit(folder/"events.jsonl",events)
    return root


class TestRead(unittest.TestCase):
    def test_owner(self):
        with tempfile.TemporaryDirectory() as d:
            root = fixture(Path(d).resolve()/"tw79-fla.012345ab")
            doc = r.read(root)
            self.assertTrue(doc["ok"])
            self.assertFalse(doc["formal"] or doc["throughput_claim"] or doc["numerical_gate_passed"])
            txt = json.dumps(doc,allow_nan=False)
            for secret in (r.sha(b"state"),r.sha(b"case 0"),r.sha(bytes(257*1024)),".bin","s1-f0"):
                self.assertNotIn(secret,txt)
            self.assertEqual(doc["mixed"]["eligible_steps"],41)
            self.assertEqual(doc["mixed"]["all_observed"]["tp4_calls"],384)
            self.assertEqual(doc["mixed"]["with_raw"]["samples_per_rank"],8)
            self.assertIsNone(doc["mixed"]["with_raw"]["forward_us_by_rank"])
            self.assertIsNone(doc["mixed"]["steps"][0]["same_rank_fla_pct"])
            self.assertEqual(doc["tail"]["eligible_steps"],10)
            self.assertEqual(doc["tail"]["without_raw"]["zero_call_steps"],3)
            self.assertEqual(doc["tail"]["without_raw"]["calls_per_rank"],336)
            self.assertEqual(doc["tail"]["steps"][0]["slowest_fla_ranks"],[])
            t = doc["tail"]["steps"][2]
            self.assertEqual(t["slowest_fla_ranks"],[3])
            self.assertEqual(t["slowest_forward_ranks"],[0])
            self.assertEqual(t["fla_us_by_rank"],[48,96,144,192])
            self.assertAlmostEqual(t["slowest_fla_same_rank_pct"][0],19200/850)
            self.assertEqual(doc["cache_steps_per_rank"],len(list(stream())))
            (root.parent/"exit_code").write_bytes(b"1\n")
            with self.assertRaisesRegex(r.AuditError,"unfinished"):
                r.read(root)

    def test_raw(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            item = capture(p,8,2,1)
            sub = p/item["name"]
            e = r.Evidence.__new__(r.Evidence)
            def run():
                e.hashes = {path:r.file_sha(path) for path in sub.iterdir()}
                return r.sample(e,p,item,8,2,[1])
            self.assertGreater(run()[0],1_500_000)
            meta = sub/"meta.json"
            original = meta.read_bytes()
            for field,value in (("shape",[1,1,1,512]),("bytes",100),("dtype","torch.float16"),
                                ("stride",[0,0,0,0]),("sha256","f"*64)):
                doc = json.loads(original)
                doc["q"][field] = value
                meta.write_bytes(json.dumps(doc).encode())
                item["sha256"] = r.file_sha(meta)
                with self.assertRaises(r.AuditError):
                    run()
            meta.write_bytes(original)
            item["sha256"] = r.sha(original)
            for blob in (bytes(100),b"1"*1024):
                (sub/"q.bin").write_bytes(blob)
                with self.assertRaisesRegex(r.AuditError,"tensor byte"):
                    run()
            (sub/"extra").touch()
            with self.assertRaisesRegex(r.AuditError,"inventory"):
                run()

    def test_timing_and_identity(self):
        x = dict(step=1,rank=2,pid=8,layout="b"*64,widths=[2,1],group="tail",
                 occurrence=3,saved=[],queries=[1]*48,us=[1.0]*48,forward_us=96)
        expected = 1,2,8,x["layout"],[2,1],[1],"tail",3
        self.assertEqual(r.event(None,None,x,expected)[2:],(48,96))
        for change in (dict(rank=True),dict(rank=0),dict(step=2),dict(pid=9),dict(layout="c"*64),
                       dict(widths=[1,2]),dict(occurrence=4),dict(group="mixed"),dict(saved=[{}]),
                       dict(queries=[2]*48),dict(queries=[1]*47),dict(us=[0.0]*48),
                       dict(us=[float("nan")]*48),dict(forward_us=10),dict(forward_us=float("inf"))):
            with self.assertRaises(r.AuditError):
                r.event(None,None,dict(x,**change),expected)
        with self.assertRaises(r.AuditError):
            r.event(None,None,dict(x,occurrence=9),(*expected[:-1],9))
        with self.assertRaises(r.AuditError):
            r.decode(b'{"step":1,"step":1}')

    def test_cache(self):
        frame = dict(rows=[["a"*64,33100,2,1],["b"*64,33270,1,0]],rank=1,step=5)
        doc = record(frame["rows"],"NONE",5)
        self.assertEqual(r.cache(doc,frame,5,1)[-1],[1])
        for change in (dict(replay=1),dict(layout="e"*64),dict(step=6),dict(states=doc["states"][1:]),
                       dict(sequence=[[[1,2],1],[[1],0]]),dict(active_bytes=7)):
            with self.assertRaises(r.AuditError):
                r.cache(dict(doc,**change),frame,5,1)
        with self.assertRaises(r.AuditError):
            r.progress([dict(frame,results=[[2],[1]])])


if __name__=="__main__":
    unittest.main()

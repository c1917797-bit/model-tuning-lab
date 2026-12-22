"""CPU-only synthetic evidence tests for target cache validation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cache41 as c


def emit(path, lines):
    path.write_bytes(b"".join(json.dumps(x,separators=(",",":")).encode()+b"\n" for x in lines))


def fixture():
    a,b = "a"*64,"b"*64
    data = [([[a,65533,3,0]], [1]),
            ([[a,65536,2,1],[b,65528,8,0]], [2,1]),
            ([[b,65536,2,1],[a,65538,2,1]], [1,1]),
            ([[a,65539,2,1],[b,65537,1,0]], [1,1])]
    return [dict(step=i,rows=rows,results=[[x] for x in counts])
            for i,(rows,counts) in enumerate(data,1)]


def cache_records(frames, root, rank, pin):
    candidate = root.name=="Bobs"
    records = [dict(schema=41,source=pin,length=65536,rank=rank,pid=10+rank,
                    logical=rank,physical=rank+2,candidate=candidate)]
    for i,frame in enumerate(frames,1):
        rows = [r[:3] for r in frame["rows"]]
        n = sum(q for _,_,q in rows)
        idx = 20*rank+1+200*int(candidate)
        seq = []
        for (_,start,q), depth in zip(rows, [[0],[1,0],[1,2],[1,0]][i-1]):
            width = 1 if start<65536 else q
            seq.append([list(range(idx,idx+width)),depth])
            idx += width
        s = idx-(20*rank+1+200*int(candidate))
        sizes = dict(k=n*512,v=n*512,ssm=s*786432,conv=(s+2*len(rows))*5120)
        states = [[j,k,sizes[k],c._sha(str((i,j,k,rank)).encode())] for j,k in c.LAYERS]
        records.append(dict(step=i,layout=c._sha(json.dumps(rows,separators=(",",":")).encode()),
                       mode="NONE" if i<3 else "FULL", replay=int(i>=3),page=128,
                       slots=c._sha(str(idx).encode()),sequence=seq,shared_bases=3,
                       active_bytes=sum(x[2] for x in states),
                       metadata_groups=[int(j%4==3) for j in range(64)],channels=2560,states=states))
    return records


class Caches(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.r,self.b = self.root/"native"/"Aobs",self.root/"candidate"/"Bobs"
        self.frames = fixture()
        for root in (self.r,self.b):
            folder=root/"q38_cache41"
            folder.mkdir(parents=True)
            for rank in range(4):
                emit(folder/f"rank-{rank}.jsonl",cache_records(self.frames,root,rank,"d"*64))

    def audit(self, root):
        with patch.object(c,"_sampler",return_value=(self.frames,list(range(10,14)),"d"*64)):
            return c.audit(root,{})

    def write(self, root, change, rank=3):
        lines=cache_records(self.frames, root, rank, "d"*64)
        change(lines)
        emit(root/"q38_cache41"/f"rank-{rank}.jsonl", lines)

    def test_exact_even_if_slots_differ_and_rows_reorder(self):
        r,b = self.audit(self.r), self.audit(self.b)
        self.assertTrue(c.compare(r,b)["exact"])
        self.assertEqual(r["summary"]["hashes"],4*4*128)
        self.assertEqual(r["summary"]["totals_over_ranks"]["full_decode"],8)
        self.assertFalse(r["summary"]["graph_internals"])
        self.assertFalse(r["summary"]["draft_model_state"])
        with self.assertRaises(ValueError):
            c.compare(b,b)

    def test_prior_mismatch_in_both_is_not_pass(self):
        for root in (self.b,self.r):
            for rank in range(4):
                self.write(root, lambda x:x[3]["sequence"][1].__setitem__(1,1), rank)
        r,b = self.audit(self.r), self.audit(self.b)
        self.assertFalse(b["summary"]["prior_depth_exact"])
        self.assertEqual(b["summary"]["first_depth_mismatches"][0],
                         dict(step=3,rank=0,slot=1,actual=1,previous_step=2,expected=2))
        self.assertFalse(c.compare(r,b)["exact"])
        self.write(self.b,lambda x:None)
        diff=c.compare(r,self.audit(self.b))
        self.assertEqual(diff["differences"],{"depths":1})

    def test_one_register_bit_and_layer_localization(self):
        r=self.audit(self.r)
        for index in (0,1,126,127):
            self.write(self.b,lambda x:x[3]["states"][index].__setitem__(3,"0"*64))
            delta=c.compare(r,self.audit(self.b))
            layer,kind=c.LAYERS[index]
            self.assertFalse(delta["exact"])
            self.assertEqual(delta["first_difference"],dict(step=3,rank=3,field=kind,layer=layer))
            self.assertNotIn("0"*64,json.dumps(delta))

    def test_reject_corrupt_or_uncovered(self):
        changes=[lambda x:x.pop(),lambda x:x.append(x[-1]),lambda x:x[0].update(pid=11),
                 lambda x:x[0].update(rank=True),lambda x:x[0].update(candidate=False),
                 lambda x:x[2].update(layout="c"*64),lambda x:x[2].update(step=1),
                 lambda x:x[2].update(replay=1),lambda x:x[3].update(replay=0),
                 lambda x:x[3].update(replay=True),lambda x:x[3].update(mode="PIECEWISE"),
                 lambda x:x[3].__setitem__("active_bytes",1),lambda x:x[3]["states"].pop(),lambda x:x[1]["metadata_groups"].pop(),
                 lambda x:x[2]["metadata_groups"].__setitem__(3,0),
                 lambda x:x[2]["sequence"].pop(),lambda x:x[2]["sequence"][0][0].pop(),
                 lambda x:x[3]["sequence"][0].__setitem__(1,0),
                 lambda x:x[3]["sequence"][0][0].__setitem__(1,x[3]["sequence"][0][0][0]),
                 lambda x:x[3]["states"][0].__setitem__(3,"z"*64),
                 lambda x:x[3]["states"][0].__setitem__(0,4)]
        for i in (0,1,6,7):
            changes.append(lambda x,i=i:x[2]["states"][i].__setitem__(2,4))
        for j,change in enumerate(changes):
            self.write(self.b,change)
            with self.subTest(case=j),self.assertRaises(ValueError):
                self.audit(self.b)
        for rank in range(4):
            self.write(self.b,lambda x:[r.update(mode="NONE",replay=0) for r in x[1:]],rank)
        with self.assertRaisesRegex(ValueError,"missing FULL"):
            self.audit(self.b)
        (self.b/"q38_cache41"/"rank-0.jsonl").unlink()
        with self.assertRaisesRegex(ValueError,"inventory"):
            self.audit(self.b)

    def test_actual_sampler_binding_34_by_512(self):
        root=self.b
        folder=root/"q38_observe"
        folder.mkdir()
        (root/"site").mkdir()
        ext=Path(c.__file__).with_name("cache41_probe.py").read_bytes()
        pin=c._sha(ext)
        (root/"site"/"tw_observe.py").write_bytes(ext)
        plan=root/"ENTRY_PLAN.json"
        plan.write_text(json.dumps(dict(plugin_hashes={"tw_observe.py":pin},
                             sources41={"cache41_probe.py":pin,"cache41.py":c.obs.digest(c.__file__)})))
        keys=[c._sha(str(j).encode()) for j in range(34)]
        cases={k:dict(ids=[7]*512,widths=[],cached=65535) for k in keys}
        cases[keys[3]]["cached"]=65536-7166
        frames=[]
        one=c.obs.token_hash([7])
        two=c.obs.token_hash([7,7])
        def append(items):
            rows,results=[],[]
            for k,pos in items:
                cached=cases[k]["cached"]
                rows.append([k,65536+pos-1,2,1] if pos else [k,cached,65536-cached,0])
                results.append([2,True,one,two,one] if pos else [1,None,one,one,None])
                cases[k]["widths"].append(min(2 if pos else 1,512-pos))
            frames.append(dict(step=len(frames)+1,rows=rows,results=results,rank=0))
        for k in keys[:2]:
            append([(k,0)])
            for pos in range(1,512,2):
                append([(k,pos)])
        append([(keys[2],0)])
        append([(keys[2],1),(keys[3],0)])
        append([(keys[2],3),(keys[3],1)]+[(k,0) for k in keys[4:]])
        for pos in range(1,512,2):
            append([(k,p) for k,p in zip(keys[2:],[pos+4,pos+2]+[pos]*30) if p<512])
        events,_,_,_=c.obs.bind(frames,cases,c.LENGTH,
                                [c.obs.geometry(f["rows"],c.LENGTH) for f in frames])
        pins={}
        for rank in range(4):
            head=dict(rank=rank,logical=rank,physical=rank+2,pid=rank+10,source=pin,length=65536)
            path=folder/f"sample-{rank}.jsonl"
            emit(path,[head]+[dict(f,rank=rank,results=None) if rank else f for f in frames])
            pins[path.name]=c.obs.digest(path)
        arm=dict(rows=list(cases.values()),events=list(events.values()),layout=[f["rows"] for f in frames],
                 summary=dict(owner=root.parent.name,trace_sha256=pins,plan_sha256=c.obs.digest(plan)))
        self.assertEqual(c._sampler(root,arm)[1],[10,11,12,13])
        with self.assertRaisesRegex(ValueError,"pid or source"):
            c.audit(root,arm)
        emit(root/"q38_cache41"/"rank-0.jsonl",cache_records(self.frames,root,0,pin))
        with self.assertRaisesRegex(ValueError,"cache step"):
            c.audit(root,arm)
        (folder/"sample-4.jsonl").touch()
        with self.assertRaisesRegex(ValueError,"sample inventory"):
            c.audit(root,arm)


if __name__=="__main__":
    unittest.main()

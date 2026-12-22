"""Synthetic, CPU-only checks of independent coverage and sealed S41 replays."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import coverage43 as c


def sample(full=True):
    keys = [c.sha(str(i).encode()) for i in range(34)]
    phases = {k:("warmup" if i<2 else "measured") for i,k in enumerate(keys)}
    frames, records, cursor, prev = [],[[] for _ in range(4)],{},{}
    def submit(requests, mode):
        i = len(frames)+1
        rows, results, seq = [],[],[]
        for j,k in enumerate(requests):
            pos = cursor.get(k,0)
            direct = k==keys[3] and pos==1
            q = 3 if not pos else 1 if direct else 2
            start = c.LENGTH+pos-1 if pos else c.LENGTH-q
            accepted = (k!=keys[2] or pos>1) if q==2 else None
            n = 1+int(accepted is True)
            rows.append([k,start,q,int(accepted is not None)])
            results.append([n,accepted])
            cursor[k] = min(pos+n,512)
            pair = [2*j+1,2*j+2] if q==2 else [2*j+1]
            seq.append([pair,prev[k] if q==2 else 0])
            prev[k] = n
        frames.append(dict(step=i,rows=rows,results=results))
        layout = c.sha(json.dumps([r[:3] for r in rows],separators=(",",":")).encode())
        for rank,rec in enumerate(records):
            slots = [[ids[::-1] if rank==2 else ids,depth] for ids,depth in seq]
            rec.append(dict(step=i,layout=layout,sequence=slots,mode=mode,
                            replay=int(mode=="FULL"),shared_bases=6))
    for k in keys[:2]:
        submit([k],"NONE")
        while cursor[k]<512:
            submit([k],"FULL")
    submit([keys[2]],"NONE")
    submit(keys[2:],"NONE")
    while any(cursor[k]<512 for k in keys[2:]):
        pending = [k for k in reversed(keys[2:]) if cursor[k]<512]
        submit(pending,"FULL" if full and len(frames)%2 else "NONE")
    return frames,records,phases


class Coverage(unittest.TestCase):
    def test_graph_cohorts_clipped_and_prior(self):
        frames,traces,phases = sample()
        answer = c.scan(frames,traces,phases)
        warm,main = answer["warmup"],answer["measured"]
        self.assertEqual((warm["emitted"],main["emitted"]),(1024,16384))
        self.assertEqual(warm["pure_decode"]["FULL"],512)
        self.assertEqual(main["steps"]["mixed"],1)
        self.assertGreater(main["pure_decode"]["NONE"],0)
        self.assertGreater(main["pure_decode_widths"]["FULL"][32],0)
        self.assertEqual(sum(main["pure_decode"].values()),main["steps"]["pure_decode"])
        for rank,stats in enumerate(main["ranks"]):
            self.assertEqual(stats["prior_mismatch"],0)
            self.assertEqual(stats["after_rejected"],1)
            self.assertEqual(stats["after_direct"],1)
            self.assertEqual(stats["plain_no_depth"],1)
            direction = "reverse" if rank==2 else "forward"
            self.assertEqual(stats["within_request_"+direction+"_adjacent"],stats["two_slot_rows"])
        self.assertNotIn(next(iter(phases)),json.dumps(answer,sort_keys=True))

    def test_warmups_do_not_give_measured_full_or_hide_error(self):
        frames,traces,phases = sample(False)
        traces[2][-1]["sequence"][0][1] = 1
        result = c.scan(frames,traces,phases)
        self.assertEqual(result["measured"]["pure_decode"]["FULL"],0)
        self.assertGreater(result["warmup"]["pure_decode"]["FULL"],0)
        self.assertEqual([x["prior_mismatch"] for x in result["measured"]["ranks"]],[0,0,1,0])
        traces[3][1]["replay"] = 0
        with self.assertRaisesRegex(ValueError,"actual graph"):
            c.scan(frames,traces,phases)

    def test_missing_rank_frame_or_layout(self):
        frames,traces,phases = sample()
        with self.assertRaisesRegex(ValueError,"rank coverage"):
            c.scan(frames,traces[:-1],phases)
        traces[2][-1]["layout"] = "0"*64
        with self.assertRaisesRegex(ValueError,"layout"):
            c.scan(frames,traces,phases)
        traces[2].pop()
        with self.assertRaisesRegex(ValueError,"rank coverage"):
            c.scan(frames,traces,phases)


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        self.h=self.root/"D"/"tw41-helpers"
        self.h.mkdir(parents=True)

    def test_full_list_binds_bytes_and_inventory(self):
        owner=self.root/"owner"
        owner.mkdir()
        (owner/"exit_code").write_bytes(b"0")
        listing=self.h/"owner.evidence"
        entry=c.sha(b"0")+"  ./exit_code\n"
        listing.write_text(entry)
        c.listing(owner,listing,True)
        listing.write_text(entry*2)
        with self.assertRaisesRegex(ValueError,"scope"):
            c.listing(owner,listing,True)
        listing.write_text(entry)
        (owner/"extra").touch()
        with self.assertRaisesRegex(ValueError,"incomplete"):
            c.listing(owner,listing,True)
        (owner/"exit_code").write_bytes(b"1")
        with self.assertRaisesRegex(ValueError,"drift"):
            c.listing(owner,listing,True)

    def test_exact_recheck_exit_and_candidate(self):
        saved=self.h/"audit"
        saved.write_bytes(b'{"replay_exact": false}\n')
        result=NS(stdout=saved.read_bytes(),returncode=2)
        with patch.object(c.subprocess,"run",return_value=result) as invoke:
            args=(self.h,"R",self.root/"R",self.root/"B","audit",saved,2)
            audit,_=c.rerun(*args)
            self.assertIs(audit["replay_exact"],False)
            argv=invoke.call_args.args[0]
            self.assertNotIn("run",argv)
            self.assertEqual(argv[argv.index("--candidate")+1],self.root/"B")
            result.returncode=0
            with self.assertRaisesRegex(ValueError,"drift"):
                c.rerun(*args)
            result.returncode=2
            saved.write_bytes(b'{}\n')
            with self.assertRaisesRegex(ValueError,"drift"):
                c.rerun(*args)

    def test_b_standalone_and_r_must_reopen_same_candidate(self):
        manifest={self.h/k:v for k,v in c.SOURCES.items()}
        b=dict(cache_summary={"prior_depth_exact":True},observed={"plan":"b"})
        r=dict(candidate_cache=b["cache_summary"],Bobs=b["observed"],
               replay_exact=True,cache={"exact":True})
        summary=dict(measured_full_observed=True,prior_depth_exact=True)
        def replay(h,prefix,case,candidate=None):
            if case=="B":
                return self.root/"B",b,summary
            self.assertEqual(candidate,self.root/"B")
            return self.root/"R",r,summary
        with patch.object(c,"listing",return_value=("wrong",manifest)), \
                self.assertRaisesRegex(ValueError,"unverified"):
            c.inspect(self.h,"tw41-c4","B")
        with patch.object(c,"listing",return_value=(c.LAUNCH,manifest)), \
                patch.object(c,"phase",side_effect=replay) as phases:
            result=c.inspect(self.h,"tw41-c4","B")
            self.assertEqual(phases.call_count,1)
            self.assertFalse(result["paired"])
            self.assertNotIn("replay_exact",result)
            summary["measured_full_observed"]=False
            result=c.inspect(self.h,"tw41-c4","R")
            self.assertFalse(result["coverage_ok"])
            self.assertTrue(result["replay_exact"])
            self.assertFalse(result["cross_step_read_credit"])
            self.assertFalse(result["performance_credit"])
            r["candidate_cache"]={}
            with self.assertRaisesRegex(ValueError,"candidate changed"):
                c.inspect(self.h,"tw41-c4","R")


if __name__=="__main__":
    unittest.main()

"""Lease checks use only local fixtures. Never load a model or claim qualification."""
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import lease169 as l
import run162 as r


class ApprovedWindow(TestCase):
    def setUp(self):
        self.w=dict(boot_id="boot",uid=51,utc_start="2026-12-24T09:00:00Z",
                    utc_stop="2026-12-26T09:00:00Z",
                    boottime_start_seconds=100,boottime_stop_seconds=172900)
        self.t=datetime.fromisoformat(self.w["utc_start"].replace("Z","+00:00")).timestamp()

    def test_both_clocks(self):
        self.assertEqual(l.remaining(self.w,102,self.t+1,"boot",51),172798)
        self.assertEqual(l.remaining(self.w,101,self.t+2,"boot",51),172798)
        for args in [(99,self.t,"boot",51),(101,self.t-1,"boot",51),
                     (172900,self.t,"boot",51),(110,self.t+172800,"boot",51),
                     (101,self.t,"other",51),(101,self.t,"boot",52)]:
            with self.assertRaises(ValueError):
                l.remaining(self.w,*args)
        with self.assertRaises(ValueError):
            l.when("2026-12-25T00:00:00")

    def test_owner_lifetime(self):
        with TemporaryDirectory() as tmp,patch.object(l,"bound",return_value=(self.w,{"window":"w"})):
            d=Path(tmp).resolve()
            owner=d/"job"
            owner.mkdir()
            t=NS(d=d)
            def clocks(start,end):
                files=[]
                for name,value in [("started_target_clock",start),("ended_target_clock",end)]:
                    p=owner/name
                    p.write_text(value)
                    files.append(l.digest(p)+"  "+name)
                (owner/"SHA256SUMS").write_text("\n".join(files))
            clocks(self.w["utc_start"],self.w["utc_stop"])
            self.assertEqual(l.closed(t,owner),{"window":"w"})
            (owner/"ended_target_clock").write_text("2026-12-24T09:01:00Z")
            with self.assertRaises(ValueError):
                l.closed(t,owner)
            for x,y in [("2026-12-24T08:59:59Z",self.w["utc_stop"]),
                        (self.w["utc_stop"],self.w["utc_start"]),
                        (self.w["utc_start"],"2026-12-26T09:00:01Z")]:
                clocks(x,y)
                with self.assertRaises(ValueError):
                    l.closed(t,owner)

    def test_root_and_manifest(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp).resolve()
            f=d/"old"
            n=d/"new"
            f.mkdir()
            n.mkdir()
            def ref(name,obj):
                p=n/name
                p.write_text(json.dumps(obj))
                return dict(path=str(p),sha256=l.digest(p),bytes=p.stat().st_size)
            win=ref("window.json",dict(self.w,target="yyp/ma",physical_npu=[2,3,4,5],
                                       logical_npu=[0,1,2,3],exclusive=True))
            owner=ref("tp4","owner")
            conf=ref("YYP_LEASE_CONFIG.json",dict(window=win,tp4_owner=owner,
                    scheduler_state=str(f/".main-state"),
                    native_group_lock="/home/chicaihong/ascend/.qwen36-npu-2-5.lock"))
            with patch.dict(l.WINDOWS,new=(win["sha256"],conf["sha256"])):
                self.assertEqual(l.bound(f,n)[1]["window"],win["sha256"])
                with self.assertRaises(ValueError):
                    l.bound(f,f)
                (n/"tp4").write_text("drift")
                with self.assertRaises(ValueError):
                    l.bound(f,n)
                (n/"window.json").write_text("{}")
                with self.assertRaises(ValueError):
                    l.bound(f,n)

    def test_capture_is_bound_to_the_new_lease(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp).resolve()
            root=d/"new"/"tw-q32-r1-a.x"/"native"
            root.mkdir(parents=True)
            stamp={"window":"new"}
            slot=dict(arm="A",key="q32-r1-a")
            plan=dict(slots=[slot],runtime=dict(common_server={}))
            t=NS(k=32,d=d/"old"/"data",h=NS(owner_dir=lambda:root.parent))
            rec=dict(slot=slot,plan=r.stage.BIND[32],port=42,qualification="sha",profiling=False,
                     argv=["--port","42"],environment_sha=r.score.q.sha_env({}),main=stamp)
            def invoke(until=1100):
                r.client.capture(t,None,None,"sha",slot,root,42,until,{})
            with patch.object(r.client,"qualification",return_value=plan), \
                 patch.object(l,"live",return_value=(stamp,100,1100)), \
                 patch.object(r.client,"profile",return_value={}), \
                 patch.object(r.client,"read",return_value=rec), \
                 patch.object(r.client,"verify_stage"),patch.dict(r.os.environ,{}), \
                 patch.object(r.client,"collect") as collect:
                invoke()
                for bad in (100,1101):
                    with self.assertRaises(ValueError):
                        invoke(bad)
                rec["main"]={"window":"old"}
                with self.assertRaises(ValueError):
                    invoke()
                collect.assert_called_once()

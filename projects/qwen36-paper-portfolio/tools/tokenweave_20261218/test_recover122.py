"""CPU-only fixtures for the closed S122 audit. No evidence is written."""
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import recover122 as r


def digest(b):
    return sha256(b).hexdigest()


class Recovery(unittest.TestCase):
    def setUp(self):
        self.scope=Path("scope")
        self.d=self.scope/"tools"
        j=self.d/r.JOB
        self.relay=j/"relay122"
        self.prefix="".join("INFO 12-23 05:12:34 "+s+"\n" for s in r.PREFIX).encode()
        self.files={self.relay/"identity":b"2372753 706008035\n",self.relay/"exit":b"1\n"}
        self.owners=[]
        launch=[]
        for name in ("fla122.py","fla94.py","piece80.py"):
            src=name.encode()
            self.files[r.HERE/name]=self.files[j/name]=src
            launch.append(digest(src)+"  "+name+"\n")
        self.files[j/"launch.sha256"]="".join(launch).encode()
        parent=[]
        for i in range(4):
            path=self.scope/f"tw122-f1-r{i}.physical-{i+2}.abc"
            self.owners.append(path)
            evt=f"event-{i}".encode()
            self.files[self.scope/"tw79-fla.fXEk5QGu"/"Bobs"/f"private79-r{i}"/"events.jsonl"]=evt
            parent.append(dict(event_sha256=digest(evt)))
            report=self.prefix+json.dumps({"rank":i}).encode()+b"\n"
            stat=f"{100+i} (python 3) S "+"0 "*18+f"{200+i} 0 0\n"
            listing=(digest(report)+"  ./fla122.json\n").encode()
            self.files.update({
                path/"exit_code":b"0\n",path/"owner.procstat":stat.encode(),
                path/"started_target_clock":b"2026-12-23T05:10:01Z\n",
                path/"ended_target_clock":b"2026-12-23T05:12:35Z\n",
                path/"fla122.json":report,path/"SHA256SUMS":listing,
                self.relay/f"audit-{i}.json":b"",
                self.relay/f"log-{i}":digest(listing).encode()+b"  SHA256SUMS\n"+r.ERROR+b"\n",
            })
        self.files[j/"parent.json"]=json.dumps({"timing79":parent}).encode()
        def read(path,pin=None):
            blob=self.files[path]
            if pin and digest(blob)!=pin:
                raise ValueError("bad pin")
            return blob
        def glob(path,pattern):
            return [d for d in self.owners if d.parent==path and d.match(pattern)]
        def audit(data,folder,rank,pin):
            self.assertEqual(data,{"rank":rank})
            self.assertEqual(folder.name,f"private79-r{rank}")
            self.assertEqual(pin,parent[rank]["event_sha256"])
            return dict(rank=rank,exact=True,advance=rank!=2,cases=[dict(step=i) for i in (531,563)])
        for p in (patch.object(r,"read",read),patch.object(Path,"glob",glob),
                  patch.object(r,"LAUNCH",digest(self.files[j/"launch.sha256"])),
                  patch.object(r,"PARENT",digest(self.files[j/"parent.json"]))):
            p.start()
            self.addCleanup(p.stop)
        p=patch.object(r.f,"audit",side_effect=audit)
        self.audit=p.start()
        self.addCleanup(p.stop)

    def test_strict_prefix(self):
        raw=self.prefix+b'{"rank": 0}\n'
        self.assertEqual(r.parse(raw),{"rank":0})
        for bad in (raw.split(b"\n",1)[1],raw.replace(b"ascend",b"other"),raw[:-1],
                    raw.replace(b"INFO",b"WARN"),raw+b"{}\n",b"{}\n",self.prefix+b'{"a": NaN}\n',
                    self.prefix+b'{"a": 0, "a": 1}\n',self.prefix+b'{"z": 1, "b": 0}\n'):
            with self.assertRaises(ValueError):
                r.parse(bad)

    def test_all_owners(self):
        result=r.recover(self.d)
        self.assertEqual(self.audit.call_count,4)
        self.assertTrue(result["exact"])
        self.assertFalse(result["formal"] or result["advance"] or result["numerical_gate_passed"])
        for i,row in enumerate(result["owners"]):
            self.assertEqual((row["owner"],row["pid"],row["ticks"],row["exit"]),
                             (self.owners[i].name,100+i,200+i,0))
            self.assertEqual(row["sha"],digest(self.files[self.owners[i]/"SHA256SUMS"]))
            self.assertEqual(row["report"],digest(self.files[self.owners[i]/"fla122.json"]))
            self.assertEqual(row["verdict"]["rank"],i)

    def test_reject_mutations(self):
        a=self.owners[0]
        events=self.scope/"tw79-fla.fXEk5QGu"/"Bobs"/"private79-r0"/"events.jsonl"
        log=self.relay/"log-0"
        for path,blob in [(self.relay/"identity",b"1 2\n"),(self.relay/"exit",b"0\n"),
                          (self.relay/"audit-0.json",b"{}"),(log,r.ERROR),
                          (log,self.files[log].replace(r.ERROR,b"another error")),
                          (a/"exit_code",b"2\n"),(a/"fla122.json",b"{}"),(events,b"changed"),
                          (a/"ended_target_clock",b"2026-12-23T05:00:00Z\n"),
                          (r.HERE/"fla122.py",b"changed"),(a/"SHA256SUMS",b""),
                          (a/"SHA256SUMS",self.files[a/"SHA256SUMS"]*2),
                          (a/"SHA256SUMS",b"0"*64+b"  ../file\n")]:
            with self.subTest(path=path),patch.dict(self.files,{path:blob}),self.assertRaises(ValueError):
                r.recover(self.d)
        self.audit.assert_not_called()

    def test_duplicate_and_failed_audit(self):
        self.owners.append(self.scope/"tw122-f1-r0.physical-2.other")
        with self.assertRaises(ValueError):
            r.recover(self.d)
        self.owners.pop()
        self.audit.side_effect=ValueError("drift")
        with self.assertRaisesRegex(ValueError,"drift"):
            r.recover(self.d)


if __name__=="__main__":
    unittest.main()

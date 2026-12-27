import copy
import unittest

from close276 import close


def sample():
    jobs={k:dict(failure=None,terminal=dict(formal=False,lossless=False),receipts=[])
          for k in ("268","270","272","275")}
    jobs["270"].update(terminal=None,failure="69d6603f761f60560a10b8a9bfcb4928a651e825e672677e821f240b56892f8f")
    jobs["268"]["terminal"]["outcome"]={"64":dict(arm="b1",matched=32,stable=True)}
    jobs["275"]["terminal"]["stable"]=True
    for role,rows,changes in (("64-116",64,28),("64-17",96,18)):
        jobs["272"]["receipts"].append(dict(data=dict(owner=role,role=role,formal=False,lossless=False,
             full_steps=True,rows=rows,exact=rows,differences={},changed=list(range(changes)),
             reproduced=list(range(changes)))))
    for k in (32,64):
        for arm in ("a1","a2","b1"):
            stage="268" if k==64 or arm=="a1" else {"a2":"270","b1":"275"}[arm]
            jobs[stage]["receipts"].append(dict(data=dict(owner=str(k)+arm,profile=k,arm=arm,
                formal=False,lossless=False,reference=dict(owner=str(k)+"a1"),pool=924,
                direct=int(arm=="b1"),apc=516096 if k==32 else 0,all_packets=True,
                comparison=dict(matched=32,same_http_rank=32,first_geometry_delta=None))))
    return jobs


class Closure(unittest.TestCase):
    def test_require_complete(self):
        jobs=sample()
        out=close(jobs)
        self.assertFalse(out["formal"] or out["lossless"])
        for stage in jobs:
            with self.subTest(stage=stage):
                bad=copy.deepcopy(jobs)
                bad[stage]["receipts"].pop()
                with self.assertRaises((ValueError,KeyError)):
                    close(bad)
        jobs["275"]["terminal"]=None
        with self.assertRaises(ValueError):
            close(jobs)

    def test_reject_qa_and_declared_pass(self):
        jobs=sample()
        jobs["272"]["receipts"][0]["data"]["full_steps"]=False
        with self.assertRaises(ValueError):
            close(jobs)
        jobs=sample()
        jobs["275"]["receipts"][0]["data"]["comparison"]["matched"]=31
        with self.assertRaises(ValueError):
            close(jobs)
        jobs["275"]["terminal"]["stable"]=False
        self.assertFalse(close(jobs)["transport"][32]["b1"]["stable"])

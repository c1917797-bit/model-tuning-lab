"""Build the opt-in diagnostic successor and test its queue policy on recorded counts.

The measured burst196.py stays byte-for-byte identical. Replaying queue counts
checks branch decisions only. It never simulates or certifies model outputs.
"""
from hashlib import sha256
import json
from pathlib import Path
from queue import Empty
import sys
from types import SimpleNamespace

import burst196

PIN="a06896ce0df5e6589c4ae4f10a8489f2773b84bd96d3ef191752f43541fc0ce6"
AUDIT="fcaf748aab398702e814e074c66d89fb5f36382a0a0b35029461c92df95850d6"


def build():
    source=Path(burst196.__file__).read_bytes().replace(b"\r\n",b"\n")
    if sha256(source).hexdigest()!=PIN:
        raise ValueError("unverified source")
    mark=b'            record("full")'
    if source.count(mark)!=1:
        raise ValueError("missing full branch")
    return source.replace(mark,b"            self._burst_pending=True\n"+mark)


def replay(attach,trace):
    # Reset the waiting queue at each boundary between serial HTTP lists.
    attempts=[]
    seen=[]
    events=[]
    class Service:
        def is_running(self):
            return True
        def _process_input_queue(self):
            pass
        def _handle_client_request(self,k,v):
            seen.append(v)
        def get(self,timeout):
            if not attempts or attempts[-1]!=self.step:
                attempts.append(self.step)
            if not self.extra:
                raise Empty
            self.extra-=1
            return ("ADD",(self.step,self.extra))
    attach(Service,"ADD",events.append,lambda:0)
    core=Service()
    core.input_queue=core
    for j,row in enumerate(trace):
        if row["reason"]=="initial" and j:
            core.scheduler.get_request_counts=lambda:(0,0)
            core._process_input_queue()
        core.step=j
        core.extra=row["added"]
        core.scheduler=SimpleNamespace(max_num_running_reqs=row["limit"],
            get_request_counts=lambda:(row["running"],row["waiting"]))
        core._process_input_queue()
    return attempts,seen


def verify(path,destination):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=AUDIT:
        raise ValueError("unexpected trace")
    trace=json.loads(raw)["trace"]
    candidate=build()
    opts={}
    exec(compile(candidate,"q196_burst.py","exec"),opts)
    before,old=replay(burst196.attach,trace)
    after,new=replay(opts["attach"],trace)
    expected=[i for i,row in enumerate(trace) if row["reason"]=="collect"]
    if (before!=expected or old!=new or len(new)!=8 or len(after)!=1
            or len(before)!=12 or not set(after)<set(before)):
        raise ValueError("queue behavior")
    with destination.open("xb") as f:
        f.write(candidate)
    return dict(attempts=[len(before),len(after)],additional_requests=len(new),
                skipped_original_elapsed_ns=sum(trace[j]["elapsed_ns"] for j in set(before)-set(after)),
                source=sha256(candidate).hexdigest(),model_validation=False)


if __name__=="__main__":
    print(json.dumps(verify(*map(Path,sys.argv[1:])),sort_keys=True))

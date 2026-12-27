"""Client, audit and scope for a separate, local vLLM 0.30 QA admission condition."""
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch
from arrival277 import Transaction,Local,path_for,check

SITE=Path(__file__).resolve().parent/"ingress"
EXTRA={"VLLM_SERVER_DEV_MODE":"0","WEAVE_PRIVATE_BATCH_SERVICE":"1"}


def options(root):
    return ["--uds",str(path_for(root)),"--middleware","cohort281.Batch"]


def configure(stack,t,batch):
    native=t.h.start
    def start(argv,env,root):
        check(argv[4:6]==["--host","127.0.0.1"] and argv[-4:]==options(root)
              and argv.count("--uds")==argv.count("--middleware")==1
              and "--enable-log-requests" not in argv and not set(env).intersection(EXTRA),
              "private transport")
        check(SITE.resolve()==SITE and [p.name for p in SITE.iterdir()]==["cohort281.py"]
              and not (SITE/"cohort281.py").is_symlink(),"middleware isolation")
        run=Transaction(root)
        run.sock.parent.mkdir(mode=0o700)
        stack.enter_context(patch.object(t.h,"ready",run.ready))
        class Submission(Local):
            def __init__(self,host,port,timeout):
                check(host=="127.0.0.1" and port>0,"local client")
                super().__init__(run.sock,timeout)
        http=SimpleNamespace(client=SimpleNamespace(HTTPConnection=Submission))
        stack.enter_context(patch.object(batch,"http",http))
        path=":".join(filter(None,[str(SITE),env.get("PYTHONPATH")]))
        return native(argv,dict(env,PYTHONPATH=path,**EXTRA),root)
    stack.enter_context(patch.object(t.h,"start",start))


def review(root):
    log=(root/"server.stdout").read_text(errors="replace")
    check("Added request " not in log and "POST /pause" not in log and
          "POST /resume" not in log,"unexpected logging or route")
    events=[json.loads(line.split("cohort281 ",1)[1]) for line in log.splitlines() if "cohort281 {" in line]
    states=re.findall(r"setting pause state to (\w+)",log)
    check(states==["PAUSED_ALL","UNPAUSED"]*len(events),"state count")
    pid=json.loads((root/"pid.json").read_bytes())["pid"]
    folders=sorted(root.glob("batch-*"))+[root/"retirement-barrier"]
    counts=[]
    last=0
    for folder,event in zip(folders,events,strict=True):
        http=json.loads((folder/"HTTP.json").read_bytes())
        count=len(json.loads((folder/"REQUEST.json").read_bytes())["prompt"])
        check(event["request"]==http["request"] and event["rid"]==sha256(http["rid"].encode()).hexdigest()
              and event["count"]==count and pid==event["pid"],"request")
        check(last<=http["begin"]<=event["begin"]<event["fence"]<=event["end"]<=http["end"],"order")
        counts.append(count)
        last=http["end"]
    return dict(prompts=counts,submissions=sum(counts),digest=sha256(json.dumps(events).encode()).hexdigest())


def shape(frames):
    return [c+g for f in frames for p,c,d,g in f["prefill"] if p and d and 7168<=c+g<=8064 and (c+g)%2==0]

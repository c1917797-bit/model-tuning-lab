"""Read-only S122 receipt recovery for the four closed MAIN single-card owners.

Check the frozen launch, MAIN receipts and failed relay before accepting
the five known plugin log lines. The original audit makes every decision.
"""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import fla122 as f
import fla94
from piece80 import need, read


HERE = Path(__file__).resolve().parent
JOB = "tw122-heads.pBDYy96Q"
LAUNCH = "ca7ae2d98ce88102cc4de45384879582c28761c60afcc92fd6a294e194c8d5a6"
PARENT = "3c892c63ec3dedade49e88360eff0ef90aa91f4a268091996df9c2b33f734b62"
ERROR = b"json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)"
PREFIX=(
    "[__init__.py:52] Available plugins for group vllm.platform_plugins:",
    "[__init__.py:54] - ascend -> vllm_ascend:register",
    "[__init__.py:57] All plugins in this group will be loaded. Set `VLLM_PLUGINS` to control which plugins to load.",
    "[__init__.py:272] Platform plugin ascend is activated",
    "[platform.py:74] Breakable CUDAGraph on Ascend is opt-in; using VLLM_USE_BREAKABLE_CUDAGRAPH=0.",
)


def parse(blob):
    try:
        json.loads(blob)
    except json.JSONDecodeError as exc:
        need(exc.pos==0 and exc.msg=="Expecting value","different JSON refusal")
    else:
        raise ValueError("unreproduced JSON refusal")
    lines=blob.decode("utf8").split("\n")
    need(len(lines)==7 and lines[-1]=="","unexpected stdout")
    for line,expected in zip(lines[:5],PREFIX):
        need(re.fullmatch(r"INFO [0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2} ",line[:20])
             and line[20:]==expected,"runtime log prefix")
    obj=json.loads(lines[5])
    need(json.dumps(obj,allow_nan=False,sort_keys=True)==lines[5],"ambiguous receipt")
    return obj


def verify(root, name, pin=None):
    raw = read(root/name, pin)
    seen = {}
    for line in raw.decode("utf8").splitlines():
        m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        need(m is not None, "malformed "+name)
        path = root/m[2]
        need(root in path.parents and ".." not in path.parts and path not in seen,
             "duplicate or escaping manifest path")
        read(path, m[1])
        seen[path] = m[1]
    return sha256(raw).hexdigest(), seen


def recover_rank(scope, relay, rank, pin):
    need(re.fullmatch(r"[a-f0-9]{64}", pin), "event pin")
    folder = scope/"tw79-fla.fXEk5QGu"/"Bobs"/f"private79-r{rank}"
    read(folder/"events.jsonl", pin)
    owners = list(scope.glob(f"tw122-f1-r{rank}.physical-{rank+2}.*"))
    need(len(owners)==1, "ambiguous MAIN owner")
    owner = owners[0]
    sha, seen = verify(owner, "SHA256SUMS")
    report = owner/"fla122.json"
    need(report in seen, "unbound report")
    log = read(relay/f"log-{rank}").splitlines()
    marker = (sha+"  SHA256SUMS").encode()
    need(read(owner/"exit_code")==b"0\n" and read(relay/f"audit-{rank}.json")==b"" and
         log.count(marker)==1 and log.count(ERROR)==1 and log.index(marker)<log.index(ERROR),
         "MAIN or original audit refusal")
    stat = read(owner/"owner.procstat").decode().strip()
    pid = int(stat.split(" ", 1)[0])
    before, sep, after = stat.rpartition(") ")
    need(sep and before.startswith(f"{pid} (") and len(after.split())>=20, "owner stat")
    ticks = int(after.split()[19])
    start, end = [read(owner/(name+"_target_clock")).decode().strip()
                  for name in ("started", "ended")]
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    need(pid>0 and ticks>0 and datetime.strptime(start,fmt)<=datetime.strptime(end,fmt),
         "owner identity or clock")
    data = parse(read(report,seen[report]))
    verdict = f.audit(data,folder,rank,pin)
    need(verdict["exact"] is True and [c["step"] for c in verdict["cases"]]==[531,563],
         "service or exit mismatch")
    return dict(owner=owner.name,pid=pid,ticks=ticks,start=start,end=end,exit=0,
                sha=sha,report=seen[report],verdict=verdict)


def recover(d):
    j = d/JOB
    relay = j/"relay122"
    _, files = verify(j,"launch.sha256",LAUNCH)
    for module in (f,fla94,f.p):
        source = Path(module.__file__).resolve()
        need(source==HERE/source.name and j/source.name in files, "unbound reader")
        read(source,files[j/source.name])
    need(read(relay/"identity")==b"2372753 706008035\n" and read(relay/"exit")==b"1\n",
         "different relay")
    frames = json.loads(read(j/"parent.json",PARENT))["timing79"]
    need(len(frames)==4,"source coverage")
    owners = [recover_rank(d.parent,relay,i,row["event_sha256"]) for i,row in enumerate(frames)]
    return dict(owners=owners,old_exit=1,exact=True,formal=False,numerical_gate_passed=False,
                advance=all(x["verdict"]["advance"] for x in owners))


if __name__=="__main__":
    d, = sys.argv[1:]
    print(json.dumps(recover(Path(d)),sort_keys=True,allow_nan=False))

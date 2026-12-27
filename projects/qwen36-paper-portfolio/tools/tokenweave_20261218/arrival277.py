"""Isolated client for a stock server. One HTTP body, no previous layouts or scores."""
from hashlib import sha256
from http.client import HTTPConnection
from pathlib import Path
import json
import os
import re
import socket
import stat
import time
from types import SimpleNamespace
from unittest.mock import patch


def check(ok,why):
    if not ok:
        raise ValueError(why)


def path_for(root):
    ident=sha256(str(root).encode()).hexdigest()[:26]
    return Path("/tmp")/("tw277-"+ident)/"api.sock"


def options(root):
    return ["--uds",str(path_for(root)),"--enable-log-requests","--max-log-len","0"]


def verify_socket(path):
    home=path.parent
    info=home.lstat()
    check(home.resolve()==home and stat.S_ISDIR(info.st_mode) and info.st_uid==os.getuid()
          and stat.S_IMODE(info.st_mode)==0o700,"private parent")
    node=path.lstat()
    check(stat.S_ISSOCK(node.st_mode) and node.st_uid==os.getuid(),"local endpoint")


class Local(HTTPConnection):
    def __init__(self,address,timeout):
        self.address=address
        super().__init__("localhost",timeout=timeout)

    def connect(self):
        verify_socket(self.address)
        self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.address))


def api(path,action):
    route={"ready":"/health","paused":"/pause?mode=keep&clear_cache=false","resumed":"/resume"}[action]
    h=Local(path,10)
    try:
        h.request("GET" if action=="ready" else "POST",route)
        r=h.getresponse()
        data=r.read(4096)
        check(r.status==200,"control "+action+" status "+str(r.status))
        if action!="ready":
            check(json.loads(data)=={"status":action},"unexpected control reply")
        return time.monotonic_ns()
    finally:
        h.close()


def additions(raw):
    lines=raw.split(b"\n")[:-1]
    return [m.group(1).decode() for line in lines if
            (m:=re.search(rb"Added request ([^\s]+)\.",line))]


def packet(ids,count):
    check(len(ids)==len(set(ids))==count and 1<=count<=32,"ADD coverage")
    return sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


class Transaction:
    def __init__(self,root):
        self.root=root
        self.sock=path_for(root)
        self.logs=[root/"server.stdout",root/"server.stderr"]

    def ready(self,service,url):
        limit=time.monotonic()+800
        while service.poll() is None and time.monotonic()<limit:
            try:
                api(self.sock,"ready")
                return
            except (FileNotFoundError,ConnectionRefusedError,socket.timeout):
                time.sleep(1)
        raise RuntimeError("private API did not become ready")

    def send(self,batch,original,folder,endpoint,body,until,rid):
        path=self.sock
        count=len(body["prompt"])
        paused=api(path,"paused")
        offsets=[p.stat().st_size for p in self.logs]
        rec=dict(paused=paused,count=count,offsets=offsets)
        class Submission(Local):
            def __init__(self,host,port,timeout):
                check(host=="127.0.0.1" and port>0,"local client")
                super().__init__(path,timeout)

            def getresponse(conn):
                limit=min(until,time.monotonic()+45)
                while time.monotonic()<limit:
                    ids=[]
                    for f,offset in zip(self.logs,offsets,strict=True):
                        with f.open("rb") as h:
                            h.seek(offset)
                            ids+=additions(h.read())
                    if len(ids)>=count:
                        rec["added"]=packet(ids,count)
                        rec["observed"]=time.monotonic_ns()
                        rec["resumed"]=api(path,"resumed")
                        return super().getresponse()
                    time.sleep(.002)
                raise TimeoutError("not all prompts received by the stock engine client")
        http=SimpleNamespace(client=SimpleNamespace(HTTPConnection=Submission))
        with patch.object(batch,"http",http):
            response=original(folder,endpoint,body,until,rid)
        batch.q.save(folder/"arrival.json",rec)
        return response


def configure(stack,t,batch):
    native=t.h.start
    original=batch.send
    def start(argv,env,root):
        check(argv[4:6]==["--host","127.0.0.1"] and argv[-5:]==options(root)
              and argv.count("--uds")==1 and "VLLM_SERVER_DEV_MODE" not in env,"private transport")
        run=Transaction(root)
        run.sock.parent.mkdir(mode=0o700)
        stack.enter_context(patch.object(t.h,"ready",run.ready))
        def send(*args):
            return run.send(batch,original,*args)
        stack.enter_context(patch.object(batch,"send",send))
        return native(argv,dict(env,VLLM_SERVER_DEV_MODE="1"),root)
    stack.enter_context(patch.object(t.h,"start",start))


def review(root):
    log=[(root/("server."+x)).read_bytes() for x in ("stdout","stderr")]
    folders=sorted(root.glob("batch-*"))+[root/"retirement-barrier"]
    ids=[]
    counts=[]
    last=0
    for folder in folders:
        def read(name):
            return json.loads((folder/name).read_bytes())
        rec=read("arrival.json")
        http=read("HTTP.json")
        count=len(read("REQUEST.json")["prompt"])
        check(last<=rec["paused"]<=http["begin"]<=rec["observed"]<rec["resumed"]<=http["end"]
              and rec["count"]==count,"boundary clock")
        after=[]
        for raw,offset in zip(log,rec["offsets"],strict=True):
            after+=additions(raw[offset:])
        group=after[:count]
        check(packet(group,count)==rec["added"],"log replay")
        ids.extend(group)
        counts.append(count)
        last=http["end"]
    all_ids=additions(log[0])+additions(log[1])
    check(ids==all_ids and len(set(ids))==len(ids),"all ADDs")
    return dict(prompts=counts,submissions=len(ids),digest=sha256(json.dumps(ids).encode()).hexdigest())

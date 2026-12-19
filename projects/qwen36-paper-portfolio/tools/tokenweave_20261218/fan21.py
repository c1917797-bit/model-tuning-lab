"""Client-only Q32 BS32 preconnect diagnostic. One fresh MAIN owner per service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import socket
import threading
import time
from types import FunctionType
import urllib.request
from urllib.parse import urlsplit

import free_compare as fc
import obs_entry as base
from q64_audit import check, closed, digest, read

HERE=Path(__file__).resolve().parent
WIDTH=32
LENGTH=32768


def bind(fn,**overrides):
    f=FunctionType(fn.__code__,dict(fn.__globals__,**overrides),fn.__name__,fn.__defaults__,fn.__closure__)
    f.__kwdefaults__=fn.__kwdefaults__
    return f


class Once(http.client.HTTPConnection):
    """No implicit reconnect or second request. Save references until audit."""
    def __init__(self,host,timeout):
        super().__init__(host,timeout=timeout)
        self.connected=False
        self.writes=[]

    def connect(self):
        check(not self.connected,"second connection")
        self.connected=True
        super().connect()

    def send(self,data):
        check(self.sock is not None,"prematurely closed connection")
        begin=time.monotonic_ns()
        super().send(data)
        self.writes.append((begin,time.monotonic_ns(),data))


def handler(client):
    current,=[h for h in client.handlers if isinstance(h,urllib.request.HTTPHandler)]
    check(type(current) is urllib.request.HTTPHandler and "http_open" not in vars(current),
          "unsupported or shared HTTP handler")
    return current


class Gate:
    """One private opener, one pre-encoded request, one already-connected socket."""
    def __init__(self,wire,base_url,key,folder,pin,barrier,deadline):
        url=urlsplit(base_url)
        check(url.scheme=="http" and url.netloc==f"127.0.0.1:{url.port}" and
              url.port and not url.path and not url.query and not url.fragment,"local endpoint only")
        self.host=url.netloc
        self.wire,self.barrier,self.deadline=wire,barrier,deadline
        self.folder,self.pin=folder,pin
        self.conn=None
        self.meta=dict(key=key,server_port=url.port,request_sha256=pin)
        self.ready=False
        self.claimed=False
        self.bound=False

    def opener(self,*args,**kw):
        check(not self.bound,"second opener")
        client=self.wire.opener(*args,**kw)
        h=handler(client)
        # Keep the original proxy/redirect configuration and urllib header,
        # request and response processing. Change only the connection factory.
        def http_open(req):
            check(req.get_method()=="POST" and req.host==self.host,"unexpected HTTP target")
            return h.do_open(self.take,req)
        h.http_open=http_open
        self.bound=True
        return client

    def wait(self,timeout=None):
        check(self.bound and self.conn is None,"barrier placement")
        # request_case closes request.json before its original barrier.
        self.body=(self.folder/"request.json").read_bytes()
        check(fc.sha(self.body)==self.pin,"encoded request changed before release")
        self.meta["encoded_ns"]=time.monotonic_ns()
        self.conn=Once(self.host,min(5,self.deadline.remaining()))
        self.conn.connect()
        self.meta["client_port"]=self.conn.sock.getsockname()[1]
        self.meta["connected_ns"]=time.monotonic_ns()
        index=self.barrier.wait(timeout=timeout)
        self.meta["wake_ns"]=time.monotonic_ns()
        self.ready=True
        return index

    def take(self,host,timeout=socket._GLOBAL_DEFAULT_TIMEOUT,**kw):
        check(self.ready and not self.claimed and self.host==host and not kw,
              "unreleased, repeated or redirected request")
        self.claimed=True
        if timeout is socket._GLOBAL_DEFAULT_TIMEOUT:
            timeout=socket.getdefaulttimeout()
        self.conn.sock.settimeout(timeout)
        self.meta["claimed_ns"]=time.monotonic_ns()
        return self.conn

    def abort(self):
        self.barrier.abort()

    def close(self):
        if self.conn is not None:
            self.conn.close()

    def receipt(self):
        check(self.claimed and self.conn.writes,"missing send evidence")
        calls=self.conn.writes
        header,split,body=b"".join(v for _,_,v in calls).partition(b"\r\n\r\n")
        check(split and header.startswith(b"POST /") and body==self.body,"sent body differs from frozen")
        check(all(l[1]<=r[0] for l,r in zip(calls,calls[1:])),"send order")
        return dict(self.meta,first_write_ns=calls[0][0],last_write_ns=calls[-1][1],
                    sends=len(calls),sent_body_sha256=fc.sha(body),body_bytes=len(body))


def fanout(wire,h,base_url,rows,out,deadline,pins,metrics,summary):
    # All 32 jobs start before the common release. No ordering after wakeup.
    def release():
        summary["release_ns"]=time.monotonic_ns()
    barrier=threading.Barrier(WIDTH+1,action=release)
    gates=[Gate(wire,base_url,key,out/key,pins[key],barrier,deadline) for key in h.KEYS[2:]]
    def worker(i):
        gate=gates[i]
        try:
            request=bind(wire.request_case,opener=gate.opener)
            result=request(base_url,h.KEYS[2+i],h.ALIAS,rows[2+i],out,deadline,gate)
            check(result["ok"],"fanout request failed")
            return result
        except BaseException:
            gate.abort()
            raise
        finally:
            gate.close()
    with ThreadPoolExecutor(max_workers=WIDTH) as pool:
        jobs=[pool.submit(worker,i) for i in range(WIDTH)]
        try:
            metrics.start()
            barrier.wait(timeout=min(30,deadline.remaining()))
            summary["measured"]=[job.result() for job in jobs]
        except BaseException:
            barrier.abort()
            for job in jobs:
                if job.done() and job.exception() is not None:
                    job.result()
            raise
        finally:
            metrics.finish()
    return [g.receipt() for g in gates]


def collect(wire,h,pins,base_url,rows,out,until):
    """Same two serial warmups, original monitoring, deadline and SSE parser."""
    deadline=wire.Deadline(until,780)
    out.mkdir(mode=0o700)
    summary=dict(schema="qwen38.c32.client-result/v1",intent="admission",arm=out.parent.name,
                 diagnostic_only=True,concurrency=WIDTH,warmups=[],measured=[],error=None)
    try:
        for i in range(2):
            s=wire.request_case(base_url,h.KEYS[i],h.ALIAS,rows[i],out,deadline)
            summary["warmups"].append(s)
            check(s["ok"],"warmup failed")
        with wire.Metrics(base_url,out,1.0,deadline) as metrics:
            metrics.sample("before")
            trace=fanout(wire,h,base_url,rows,out,deadline,pins,metrics,summary)
            metrics.sample("after")
        h.write(out/"FAN21.json",dict(release_ns=summary["release_ns"],connections=trace))
    except BaseException as exc:
        summary["error"]=type(exc).__name__
        raise
    finally:
        h.write(out/"CLIENT_RESULT.json",summary)


def setup(helpers):
    ctx=base.setup(helpers,LENGTH,None)
    h=ctx.h
    _,ctx.probe=ctx.mp.helpers(helpers)
    ctx.wire,_=ctx.probe.load_transport()
    check(list(h.KEYS)==fc.KEYS and h.BASE==fc.BASE and
          "opener" in ctx.wire.request_case.__code__.co_names and
          ctx.wire.request_case.__globals__.get("opener") is ctx.wire.opener,
          "transport changed")
    check(handler(ctx.wire.opener()) is not handler(ctx.wire.opener()),"shared opener")
    root=ctx.scope/ctx.baseline/"native"/"client"
    ctx.requests={k:digest(root/k/"request.json") for k in h.KEYS}
    check(fc.sha("".join(ctx.requests.values()).encode())==fc.INPUTS[LENGTH][1],"historical body drift")
    return ctx


def client_plan(ctx):
    return dict(driver_sha256=digest(Path(__file__)),pinned_wire=ctx.pins["timed_c32_client"],
                request_set_sha256=fc.INPUTS[LENGTH][1],connections=WIDTH,barrier_parties=WIDTH+1,
                one_release=True,reused_server=False,server_scheduler_changed=False)


def run(ctx):
    h=ctx.h
    def write(path,data):
        if path.name=="ENTRY_PLAN.json":
            check(data["arm"]=="A" and data["plugins"]==fc.BASE and data["plugin_sha"] is None and
                  data["base_env_sha"]==ctx.env_sha,"native launch drift")
            data=dict(data,fan21=client_plan(ctx))
        h.write(path,data)
    def client(base_url,rows,out,until):
        collect(ctx.wire,h,ctx.requests,base_url,rows,out,until)
    # Execute the pinned run_arm.py service function verbatim with only its
    # local client and entry-plan writer replaced. Its independent audit stays.
    bind(h.run,collect=client,write=write)("A",8064)


def check_network(trace,release,rows,port):
    conns=trace["connections"]
    check(release==trace["release_ns"] and len(conns)==len(rows)==WIDTH and
          len({c["client_port"] for c in conns})==WIDTH,"connection count or barrier")
    for key,c,r in zip(fc.KEYS[2:],conns,rows):
        check(c["key"]==key and c["request_sha256"]==c["sent_body_sha256"]==r["request"]
              and 0<c["client_port"]<65536 and c["server_port"]==port and c["body_bytes"]>0
              and c["sends"]>0,"connection binding")
        times=[c["encoded_ns"],c["connected_ns"],release,c["wake_ns"],r["submit"],
               c["claimed_ns"],c["first_write_ns"],c["last_write_ns"],r["first"],r["end"]]
        check(all(type(t) is int and t>0 for t in times) and times==sorted(times),
              "connection or release chronology")
    check(max(c["last_write_ns"] for c in conns)<min(r["first"] for r in rows),"partial release")
    def elapsed(key):
        return (max(c[key] for c in conns)-release)/1e6
    return dict(preconnected=WIDTH,release_to_last_wake_ms=elapsed("wake_ns"),
                release_to_last_first_write_ms=elapsed("first_write_ns"),
                release_to_all_sent_ms=elapsed("last_write_ns"),
                release_to_last_submit_ms=(max(r["submit"] for r in rows)-release)/1e6)


def inspect(ctx,owner):
    check(owner.parent==ctx.scope and owner.name!=ctx.baseline,"owner scope")
    closed(owner)
    root=owner/"native"
    plan=read(root/"ENTRY_PLAN.json")
    check(plan["fan21"]==client_plan(ctx) and plan["base_env_sha"]==ctx.env_sha and
          plan["argv"]==base.command(ctx,plan["port"]) and
          plan["window_sha"]==digest(ctx.scope/"window.json"),"client, environment or launch changed")
    summary,_,_=ctx.probe.examine(owner,"A")
    check(summary==read(root/"DIAGNOSTIC.json"),"native verification changed")
    check([n or 0 for n in summary["warm_apc"]]==[0,16128] and summary["measured_apc"]==16128,
          "APC contamination")
    doc=fc.load(owner,"A1")
    trace=root/"client"/"FAN21.json"
    records=read(trace)
    network=check_network(records,doc["release"],doc["rows"][2:],plan["port"])
    for c in records["connections"]:
        check(c["body_bytes"]==(root/"client"/c["key"]/"request.json").stat().st_size,"body length")
    doc["info"].update(network=network,trace_sha256=digest(trace),warmup_apc=summary["warm_apc"],
                       measured_apc=summary["measured_apc"])
    return doc


def pair(a,b):
    check(a["ident"]==b["ident"] and a["release"]!=b["release"] and a["pid"]!=b["pid"] and
          all(a["info"][k]!=b["info"][k] for k in ("owner","trace_sha256","sse_set_sha256")) and
          all((x["request"],x["cached"])==(y["request"],y["cached"])
              for x,y in zip(a["rows"],b["rows"])),"arm reuse or request drift")
    result=fc.pair(a,b,True)
    result["exact_all"]=result["measured_exact"]==WIDTH and result["warm_exact"]==2
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("--helpers",required=True,type=Path)
    parser.add_argument("--owner",type=Path)
    parser.add_argument("--other",type=Path)
    args=parser.parse_args()
    check((args.action=="audit")==bool(args.owner) and (not args.other or args.owner),
          "audit requires --owner [--other]")
    ctx=setup(args.helpers.resolve(strict=True))
    if args.action=="run":
        check(base.q64.sha_env(ctx.env)==ctx.env_sha,"base environment")
        run(ctx)
        return
    report=dict(formal_performance=False,causal_attribution=False,actual_worker_slots=False,
                length=LENGTH,bs=WIDTH,output=512,plan=client_plan(ctx))
    if args.action=="plan":
        report.update(plan_only=True,authorized_run=False,env_match=base.q64.sha_env(ctx.env)==ctx.env_sha)
    else:
        a=inspect(ctx,args.owner.resolve(strict=True))
        report.update(A1=a["info"])
        if args.other:
            b=inspect(ctx,args.other.resolve(strict=True))
            report.update(A2=b["info"],pair=pair(a,b))
    print(json.dumps(report,sort_keys=True,separators=(",",":"),allow_nan=False))
    if args.other and not report["pair"]["exact_all"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()

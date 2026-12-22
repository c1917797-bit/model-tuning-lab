"""CPU-only Q32/Q64 ingress experiment. Every response is HTTP 422.

Run in D/tw19wd with ingress41 on PYTHONPATH. One fresh interpreter per
length, e.g. python3 -B - "$D" 65536 --runs 6 < "$F/wire41.py".
No engine, historical admission order, successful inference or timing claim.
Only aggregate body-receipt order statistics leave the evidence host.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import multiprocessing as mp
import os
from pathlib import Path
import selectors
import socket
import tempfile
import threading
import time
from types import SimpleNamespace as NS

import ingress41 as pump
from fan21 import base,check,digest,fc,read

KEYS = tuple(fc.KEYS)
REPLY = (b"HTTP/1.1 422 Unprocessable Entity\r\nConnection: close\r\n"
         b"Content-Length: 0\r\nX-Diagnostic: wire41-no-inference\r\n\r\n")


def prepare(d,length):
    """Use only the frozen-input and wire portion of obs_entry.setup.

    Loading full service contexts would also re-open prior model answers.
    The input helper and request-set digest suffice for this transport test.
    """
    check(base.HERE == d/"tw19wd" and length in fc.INPUTS, "helper directory or length")
    modules = pump.identity()
    check(modules["client"]=="9b7f741ffd8f73bf983288d7682c0812ca44429b0c9a414d0071fd017e966dde"
          and modules["helper"]=="673852f6f99c60e0b20efefbe71e1cecb0d6b33e26ecde77a31be71dbaa7f317",
          "ingress source drift")
    helpers = d/"pressure02"
    src = base.HERE/"mp_run.py"
    if not src.is_file():
        src = base.HERE.parent/"mixed_q38_20261218"/"mp_run.py"
    tools = base.q64.load(src,base.q64.MP)
    h,probe = tools.helpers(helpers)
    _,rows = h.inputs()
    wire,verifier = probe.load_transport()
    check(tuple(h.KEYS)==KEYS and digest(wire.__file__)==modules["wire"]
          and wire.request_case.__globals__.get("opener") is wire.opener, "wire identity")
    if length==65536:
        cap = base.q64.load(helpers/"capacity_q64.py",base.q64.CAP)
        rows = cap.frozen(d/"natural-q64.QArrOr70/private/frozen.json")
        cap.adapt(wire,verifier,h.ALIAS,rows)
    check(wire.INPUT == length and len(rows)==34 and all(len(r)==length for r in rows),
          "prompt set")
    expected = [fc.sha(wire.canonical(wire.request_body(h.ALIAS,row))) for row in rows]
    check(fc.sha("".join(expected).encode()) == fc.INPUTS[length][1] and len(set(expected))==34,
          "request body drift")
    return NS(wire=wire,rows=rows,alias=h.ALIAS,pins=expected,length=length)


def receive(listener,width):
    """Record the exact order of complete reads on a separate event loop.

    Defer digesting and the negative replies until all bodies are in. The
    receiver has no prompt list or key mapping. It cannot reorder by content.
    """
    streams,received = {},[]
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(listener,selectors.EVENT_READ)
            while len(received)<width:
                events = selector.select(30)
                check(events, "loopback timeout")
                for event,_ in events:
                    sock = event.fileobj
                    if sock is listener:
                        new,addr = listener.accept()
                        new.setblocking(False)
                        streams[new] = NS(port=addr[1],data=bytearray(),start=None)
                        selector.register(new,selectors.EVENT_READ)
                        check(len(streams)<=width and addr[0]=="127.0.0.1", "extra connection")
                        continue
                    s = streams[sock]
                    part = sock.recv(256*1024)
                    check(part, "truncated HTTP body")
                    s.data.extend(part)
                    if s.start is None:
                        pos = s.data.find(b"\r\n\r\n")
                        if pos<0:
                            check(len(s.data)<16384, "unbounded header")
                            continue
                        headers = s.data[:pos].split(b"\r\n")
                        check(headers[0]==b"POST /v1/completions HTTP/1.1", "unexpected HTTP method")
                        n, = [int(x[15:]) for x in headers if x.lower().startswith(b"content-length:")]
                        check(0<n<=2**20, "invalid body length")
                        s.start,s.end = pos+4,pos+4+n
                    check(len(s.data)<=s.end, "trailing bytes")
                    if len(s.data)==s.end:
                        received.append((sock,time.monotonic_ns()))
                        selector.unregister(sock)
            result = []
            for sock,stamp in received:
                s = streams[sock]
                result.append((s.port,fc.sha(s.data[s.start:]),stamp,s.end-s.start))
            for sock,_ in received:
                sock.settimeout(5)
                sock.sendall(REPLY)
            return result
    finally:
        for sock in streams:
            sock.close()


def serve(channel):
    with socket.socket() as listener,channel:
        listener.bind(("127.0.0.1",0))
        listener.listen(64)
        listener.setblocking(False)
        channel.send(listener.getsockname()[1])
        channel.send(receive(listener,1)+receive(listener,1)+receive(listener,32))


def submit(c,port,out,candidate):
    """Same serial warmups, release callback and 33-party barrier as collect().
    There is no metrics poll or synthetic service-success requirement.
    """
    base_url = f"http://127.0.0.1:{port}"
    clock = time.clock_gettime(time.CLOCK_BOOTTIME) if hasattr(time,"CLOCK_BOOTTIME") else time.monotonic()
    deadline = c.wire.Deadline(clock+360,1500 if c.length==65536 else 780)
    releases = []
    barrier = threading.Barrier(33,action=lambda:releases.append(time.monotonic_ns()))
    with pump.Wire(c.wire) if candidate else nullcontext(c.wire) as wire:
        def issue(i):
            r = wire.request_case(base_url,KEYS[i],c.alias,c.rows[i],out,deadline,
                                  barrier if i>=2 else None)
            check(r["ok"] is False, "synthetic reply must never succeed")
            return time.monotonic_ns()
        done = [issue(0),issue(1)]
        with ThreadPoolExecutor(max_workers=32) as pool:
            jobs = [pool.submit(issue,i) for i in range(2,34)]
            try:
                barrier.wait(timeout=min(30,deadline.remaining()))
                done.extend(j.result() for j in jobs)
            finally:
                barrier.abort()
    release, = releases
    return release,done,wire.trace() if candidate else None


def audit(c,out,received,release,done,trace,port):
    check(len(received)==len(done)==34 and len({x[0] for x in received[2:]})==32
          and [x[1] for x in received[:2]]==c.pins[:2], "cohort or warmups")
    by_hash = {row[1]:row for row in received}
    check(len(by_hash)==34 and set(by_hash)==set(c.pins) and done[1]<=release,
          "missing or altered body")
    if trace is not None:
        check(len(trace)==32 and release<=min(x["posted_ns"] for x in trace)
              <=min(x["connect_ns"] for x in trace) and
              max(x["connect_ns"] for x in trace)<=min(x["first_write_ns"] for x in trace),
              "unexpected connect or release chronology")
    for i,(key,pin) in enumerate(zip(KEYS,c.pins)):
        path = out/key
        rec = read(path/"receipt.json")
        peer,_,stamp,size = by_hash[pin]
        check(rec["key"]==key and rec["request_sha256"]==digest(path/"request.json")==pin
              and rec["http_status"]==422 and rec["error"] and not rec["output_token_ids"],
              "expected real request and controlled HTTP failure")
        begin = release if i>=2 else done[i-1] if i else 0
        check(begin<=rec["submit_ns"]<=stamp<=done[i], "receiver chronology")
        if i>=2 and trace is not None:
            x = trace[i-2]
            check(x["key"]==key and x["client_port"]==peer and x["server_port"]==port
                  and x["writes"]>=1 and x["request_sha256"]==pin and x["body_bytes"]==size
                  and x["encoded_ns"]<=release<=x["wake_ns"]<=rec["submit_ns"]<=x["claimed_ns"]
                  <=x["posted_ns"]<=x["first_write_ns"]<=x["last_write_ns"]<=done[i],
                  "sender and receiver mismatch")
    check(max(row[2] for row in received) <= min(done[2:]), "early response")
    names = dict(zip(c.pins,KEYS))
    return [names[x[1]] for x in received[2:]]


def burst(c,candidate):
    ctx = mp.get_context("fork" if os.name=="posix" else "spawn")
    rx,tx = ctx.Pipe(duplex=False)
    with tempfile.TemporaryDirectory(prefix="wire41-") as tmp,rx,tx:
        server = ctx.Process(target=serve,args=(tx,))
        server.start()
        tx.close()
        try:
            check(rx.poll(10), "loopback startup timeout")
            port = rx.recv()
            check(type(port) is int and 0<port<65536, "bad listener")
            release,done,trace = submit(c,port,Path(tmp),candidate)
            check(rx.poll(10), "missing loopback receipt")
            received = rx.recv()
            server.join(5)
            check(server.exitcode==0, "receiver exit")
            return audit(c,Path(tmp),received,release,done,trace,port)
        finally:
            if server.is_alive():
                server.terminate()
            server.join()
            server.close()


def run(c,n):
    check(n>=2,"at least two repetitions")
    samples = {"threads":[],"pump":[]}
    for i in range(n):
        for candidate in ((False,True) if i%2==0 else (True,False)):
            samples["pump" if candidate else "threads"].append(burst(c,candidate))
    return dict(input_tokens=c.length,independent_connections=32,synthetic_http_422=n*2*34,
                workload_body_match=True,collector_metrics=False,origin="loopback full-body reads",
                worker_observed=False,model_run=False,formal=False,throughput_claim=False,
                orders={name:pump.dispersion(series) for name,series in samples.items()})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("d",type=Path)
    cli.add_argument("length",type=int,choices=(32768,65536))
    cli.add_argument("--runs",type=int,default=6)
    args = cli.parse_args()
    os.umask(0o077)
    os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
    print(json.dumps(run(prepare(args.d.resolve(strict=True),args.length),args.runs)))

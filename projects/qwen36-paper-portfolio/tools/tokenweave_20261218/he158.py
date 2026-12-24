"""Qualify a heapq-preloaded copy of the isolated S57 grader on yyp."""
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch
import os, sys, json, io
HERE=Path(__file__).resolve().parent
D=HERE.parent
U=D.parent.parent/"qwen38-v030-quality-full-ready.ERGCUUjW"
Y=D/"tw142-queue.utN3uESI"
W=D/"tw151-q32.5V4GBBzv"
sys.path.insert(0,str(Path.cwd()))
import he57 as h
import score57
from smoke57 import need, pin
from hashlib import sha256
SOURCES={
    "/usr/lib64/python3.11/heapq.py":"6d43277e5c76fc0f073cd388fcff852d14d068f6bb6d4886c340f8b75a1229a9",
    "/usr/lib64/python3.11/lib-dynload/_heapq.cpython-311-aarch64-linux-gnu.so":"cf3a8bedd4191f629b736cc814a270fcc752d8e0feab8bfed34b41ac3ef779b9",
}

@contextmanager
def worker(build=False):
    need(Path.cwd() in (W,Y) and Path(h.__file__).parent==Path.cwd(),"pinned queue")
    for p,digest in SOURCES.items():
        need(h.digest(Path(p))==digest,"heapq runtime")
    timed,verify,checked=h.runtime(U)
    path=HERE/"worker158.py"
    source=pin(timed.WORKER,h.PINS["humaneval_timed_worker.py"])
    needle=b"\nimport bisect\n"
    need(source.count(needle)==1,"one preload")
    expected=source.replace(needle,needle+b"import heapq\n")
    if build:
        with path.open("xb") as fd:
            fd.write(expected)
    need(h.digest(path)==sha256(expected).hexdigest(),"only heapq added")
    need(timed is verify.timed and verify.policy_function(path)==verify.policy_function(timed.WORKER),
         "kernel policy")
    with patch.object(timed,"WORKER",path):
        yield timed,verify,checked

def qualify():
    out=HERE/"fixture.json"
    with worker(True) as (timed,verify,checked):
        sys.argv=[str(verify.__file__),"--authored-official-fixtures-only","--out",str(out)]
        with patch.object(timed,"actual_runtime",return_value=checked), redirect_stdout(io.StringIO()):
            need(verify.main()==0,"fixture gate")
        from score_humaneval_full_local import verify_timing
        record=verify_timing(out)
        t=timed.evaluate(checked[1],"import heapq\nassert heapq.nsmallest(2,[3,1,2])==[1,2]\n")
        need(t["outcome"]=="passed","heapq fixture")
        r=json.loads(out.read_bytes())
        print(json.dumps(dict(reference=record,worker=h.digest(timed.WORKER),matched=r["whole_suite_matched"],
            limits=r["boundary_checks"],wall=r["isolated_wall_seconds"],heapq=t["outcome"],status=r["status"])))

@contextmanager
def protected(fixture_sha):
    # First recheck all original S57 deployment controls with the unmodified worker.
    original=score57.scorer(D)
    with worker() as (timed,verify,checked):
        from score_humaneval_full_local import verify_timing
        need(original[0] is timed and verify_timing(HERE/"fixture.json")["sha256"]==fixture_sha,"fixture")
        with patch.object(score57,"scorer",side_effect=lambda d:original if d==D else None):
            yield

if __name__=="__main__":
    os.umask(0o077)
    qualify()

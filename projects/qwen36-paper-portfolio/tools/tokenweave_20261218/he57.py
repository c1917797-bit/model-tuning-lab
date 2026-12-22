"""Requalify the original timed HumanEval scorer on the current system Python.

Only the reference-solution fixtures run here. The original bundle and its
stale Python pin remain unchanged. No model completions enter this program.
"""
import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

OLD = "0dab0f559ba4f2935fa3c3f6e31d5ac5235de7a3dfd4f3fdec84b935ebe6efcb"
HOST = Path("/usr/bin/python3.11")
CURRENT = "9398f5451bc85bd2754fe7a17aca793880a10fbce4d686f829b62b2226a369bf"
SEC = Path("/usr/lib64/libseccomp.so.2.5.4")
FILTER = "a3aaaee351c2e26690fdc5398444e40d4ce3e9554206c376105e570ae99c5c27"
LIB = "84cb9d19eb3ac12c6dcaaedd769fb22b8794c036decf9d03a27a5c5c6fbe1f49"
PINS = {
    "verify_humaneval_timed_authored_v2.py":"e8fe1a465e950e2a4ef9ee2f7aa6160e9d231a0c6726347bb44281bf500f4821",
    "assess_humaneval_full_capsule.py":"ae700abf2152b120c47ffdcf5607b276ad17582cfd7c1a5affd607e6cbafb9a4",
    "humaneval_timed_capsule.py":"e1d1acc10b70de0c55a5426471d51fc9d5cfacddfbf3bb3d65c9ce468ddbb696",
    "humaneval_timed_worker.py":"39a01b40c35655af729f142c6fac783724ad2b023f12dc1d57facf546375331c",
    "score_humaneval_full_local.py":"aa60ec39cff6da96af5715ed6ad39d8c8a272f090cdddce65d904131d1527ec9",
    "pure_function_worker_full_fixture.py":"1fca92cc62664f7a9eea8416aa119251894166e6b95050c57be2b1315a83f89d",
}


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    need(p.is_file() and not p.is_symlink() and p.resolve()==p,"unexpected path")
    return sha256(p.read_bytes()).hexdigest()


def runtime(u):
    need(u.name=="qwen38-v030-quality-full-ready.ERGCUUjW" and u.resolve()==u, "suite")
    for path,pin in PINS.items():
        need(digest(u/path)==pin,"source mismatch "+path)
    need(digest(HOST)==CURRENT and digest(SEC)==FILTER and
         digest(Path("/usr/lib64/libpython3.11.so.1.0"))==LIB,"runtime mismatch")
    lines=subprocess.check_output(["/usr/bin/rpm","-qf",str(HOST),"--dump"],text=True)
    records=[l.split() for l in lines.splitlines() if l.startswith(str(HOST)+" ")]
    need(len(records)==1 and records[0][3]==CURRENT and records[0][5:7]==["root","root"],
         "installed interpreter identity")
    sys.path.insert(0,str(u))
    import humaneval_timed_capsule as timed
    import verify_humaneval_timed_authored_v2 as verify
    from prepare_full_quality import ref, check, json_file
    need(Path(timed.__file__)==u/"humaneval_timed_capsule.py" and
         Path(verify.__file__)==u/"verify_humaneval_timed_authored_v2.py"
         and timed.WORKER==u/"humaneval_timed_worker.py", "runner")
    source,capsule,official,cases,previous=timed.source_check()
    controls=json_file(check(previous))
    need(controls["host_runtime"]==dict(bytes=67632,path=str(HOST),sha256=OLD) and
         capsule.HOST_RUNTIME.resolve()==HOST and ref(capsule.HOST_RUNTIME)==dict(
             bytes=67632,path=str(HOST),sha256=CURRENT) and
         capsule.SECCOMP_RUNTIME.resolve()==SEC and
         ref(capsule.SECCOMP_RUNTIME)==controls["libseccomp_runtime"] and
         len(cases)==164 and ref(timed.WORKER)["sha256"]==timed.WORKER_SHA, "prior boundary")
    return timed,verify,(source,capsule,official,cases,previous)


def fixtures(u,out):
    need(not out.exists() and not out.with_suffix(".runtime").exists(), "unique evidence")
    timed,verify,checked=runtime(u)
    # Rebind the runtime probe only in this offline fixture process.
    # Preserve the module identity so the 1 ms bootstrap negative control
    # actually applies to the timer used by the original evaluator.
    sys.argv=[str(verify.__file__),"--authored-official-fixtures-only","--out",str(out)]
    need(verify.timed is timed,"fixture evaluator mismatch")
    with patch.object(timed, "actual_runtime", return_value=checked):
        need(verify.main()==0,"fixture gate")
    from score_humaneval_full_local import verify_timing
    proof=verify_timing(out)
    info=dict(previous=OLD,current=CURRENT,libpython=LIB,seccomp=FILTER,worker=timed.WORKER_SHA,
              report=proof,source=digest(Path(__file__).resolve()),fixtures_only=True)
    with out.with_suffix(".runtime").open("x") as f:
        print(json.dumps(info,sort_keys=True),file=f)


if __name__=="__main__":
    fixtures(*(Path(v).absolute() for v in sys.argv[1:]))

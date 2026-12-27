"""Start the numerical witness only after both default-install services exit."""
import json
import os
from pathlib import Path
import sys
import time
from control251 import HERE, q, check, read, save, digest, fixed, CLAIM


PIN="69834ff653081ba026bd811cb68f4c2193e7334a6421065ad76324cd4b1eda88"
FOLLOW="10583ec1db4323212ea920d9cc0eee590c724e9935d5b0967ce24b117cd560a2"
NAME="tw202-pairs.install249.xVh5W0FY"
JOB="5aa52fa171a2e77de4620237c26bbaacf3f7d3c650640044699b247094cb4585"


def ready():
    path=q.E/NAME
    check(digest(path/"launch.sha256")==JOB,"bound jobs")
    for k in ("32","64"):
        check(not (path/f"failure{k}.json").exists(),"preceding failure")
        term=path/f"terminal{k}.json"
        if not term.exists():
            return False
        r=read(path/f"result{k}.json")
        check(read(term)["result"]==digest(path/f"result{k}.json")
              and read(q.E/f"tw249-{k}-claim.json")==read(path/f"identity{k}.json")
              and r["launch"]==JOB and r["proof"]["direct_calls"]>0
              and read(q.E/r["owner"]/"exit_code")==0,"previous service")
    return True


def main():
    window=fixed(PIN)
    f=read(q.E/"tw249-follow-claim.json")
    check(f["sha"]==FOLLOW and digest(q.E/f["stage"]/"serial249.py")==FOLLOW and
          not CLAIM.exists() and not (HERE/"queue.log").exists(),"previous identity")
    me=dict(pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
            job=HERE.name,launch=PIN,sha=digest(Path(__file__)))
    save(q.E/"tw251-follow-claim.json",me)
    print(json.dumps(me),flush=True)
    until=time.monotonic()+5500
    while not ready():
        q.live(window)
        check(time.monotonic()<until,"sequence timer")
        try:
            ticks=int(Path(f"/proc/{f['pid']}/stat").read_text().rsplit(")",1)[1].split()[19])
        except FileNotFoundError:
            ticks=None
        if ticks!=f["ticks"]:
            check(ready(),"predecessor stopped")
            break
        time.sleep(10)
    q.live(window)
    check(not CLAIM.exists() and me["sha"]==digest(Path(__file__)),"duplicate")
    print("verified both ordinary installs",flush=True)
    with (HERE/"queue.log").open("x") as log:
        os.dup2(log.fileno(),1)
        os.dup2(log.fileno(),2)
        os.execv(sys.executable,[sys.executable,"-B",str(HERE/"control251.py"),"collect",PIN])


if __name__=="__main__":
    os.umask(0o077)
    main()

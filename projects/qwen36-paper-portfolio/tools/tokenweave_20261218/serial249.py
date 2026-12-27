"""One-shot ordinary-install checks. Each child owns its own MAIN admission."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

HERE=Path(__file__).resolve().parent
E=HERE.parent
OWN="tw202-pairs.install249.xVh5W0FY"
PIN="5aa52fa171a2e77de4620237c26bbaacf3f7d3c650640044699b247094cb4585"
PREV=[
  ("245","tw202-pairs.verify245.ltpY525f","c41c1a511f59548b9b66b82572a2bae59fca6c4e7d022b5ecd519644d753456a"),
  ("248","tw202-pairs.control248.wmEAQUFg","deba3bad04e620467ed2c5cbbfe50a16d4da72faed275e0d619e4b1ebbd8b542")]
WHEEL="fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93"


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(name,pin):
    path=E/name
    check(path.resolve(strict=True)==path and digest(path/"launch.sha256")==pin,"binding")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=path,check=True)
    return path


def previous(number,name,pin):
    folder=binding(name,pin)
    ident=read(folder/"identity.json")
    check(ident==read(E/("tw"+number+"-claim.json")) and ident["job"]==name and ident["launch"]==pin,"claim")
    finish=time.monotonic()+3800
    while not (folder/"terminal.json").is_file():
        check(not (folder/"failure.json").exists() and time.monotonic()<finish,"previous stage")
        try:
            ticks=int(Path(f"/proc/{ident['pid']}/stat").read_text().rsplit(")",1)[1].split()[19])
        except FileNotFoundError:
            ticks=None
        if ticks!=ident["ticks"]:
            check((folder/"terminal.json").is_file(),"lost controller")
            break
        time.sleep(10)
    r=read(folder/"result.json")
    owner=E/r["owner"]
    check(not (folder/"failure.json").exists() and not r["formal"] and not r["lossless"]
          and owner.resolve(strict=True).parent==E and read(owner/"exit_code")==0,"terminal")
    if number=="245":
        check(r["wheel"]==WHEEL and r["launch"]==pin and r["coverage"]["projection_steps"]>0
              and r["proof"]["output_checks"]==r["proof"]["input_checks"]>0,"numerics")
    if number=="248":
        check(digest(folder/"result.json")==read(folder/"terminal.json")["result"]
              and r["blocks"]==924 and r["plan"]["automatic_pool"],"native witness")
    print("verified",number,owner.name,flush=True)


def main():
    check(E.name=="e2e-48h-20261226T102424Z.2xVT5rEr" and HERE==Path.cwd()
          and HERE.name.startswith("tw249-follow."),"scope")
    ident=dict(stage=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               sha=digest(Path(__file__)))
    with (E/"tw249-follow-claim.json").open("x") as f:
        json.dump(ident,f)
    print(json.dumps(ident),flush=True)
    for job in PREV:
        previous(*job)
    for k in ("32","64"):
        job=binding(OWN,PIN)
        claim=E/f"tw249-{k}-claim.json"
        check(not claim.exists() and not any((job/f"{n}{k}.json").exists()
              for n in ("identity","terminal","failure","result")),"duplicate")
        with (job/f"queue{k}.log").open("x") as log:
            sp.run([sys.executable,"-B","control249.py","collect",PIN,k],
                   cwd=job,stdout=log,stderr=sp.STDOUT,check=True)
        r=read(job/f"result{k}.json")
        term=read(job/f"terminal{k}.json")
        check(read(claim)==read(job/f"identity{k}.json") and r["launch"]==PIN and r["profile"]==int(k)
              and r["wheel"]==WHEEL and not r["formal"] and not r["lossless"]
              and len(r["proof"]["pids"])==4 and term["result"]==digest(job/f"result{k}.json")
              and read(E/r["owner"]/"exit_code")==0,"post-flight")
        print("verified",k,r["owner"],flush=True)


if __name__=="__main__":
    os.umask(0o077)
    main()

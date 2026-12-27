"""One-shot diagnostic sequence. Each controller independently acquires and releases MAIN."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time


ROOT="e2e-48h-20261226T102424Z.2xVT5rEr"
HERE=Path(__file__).resolve().parent
E=HERE.parent
WHEEL="fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93"
JOBS=[
    ("tw202-pairs.clean242.dMtgvpdb","cdb070deeebf2c5fa00acd7d6c000d577d47be257230a5a2210d7fa6a3f3ed15","242b"),
    ("tw202-pairs.threads244.uM9aTopH","d7c6568d661ea7a6b544e9c7bd37edf38b8971ac4949aa2f95efd135a7c886a4","244"),
    ("tw202-pairs.verify245.ltpY525f","c41c1a511f59548b9b66b82572a2bae59fca6c4e7d022b5ecd519644d753456a","245"),
]


def check(value,why):
    if not value:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def binding(name,pin,stage):
    job=E/name
    check(job.resolve(strict=True)==job and
          hashlib.sha256((job/"launch.sha256").read_bytes()).hexdigest()==pin,"job")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=job,check=True)
    return job


def completed(job,pin,stage):
    ident=read(job/"identity.json")
    check(ident==read(E/("tw"+stage+"-claim.json")) and ident["launch"]==pin
          and ident["job"]==job.name and not (job/"failure.json").exists(),"controller")
    row=read(job/"result.json")
    owner=E/row["owner"]
    check((job/"terminal.json").is_file() and row["wheel"]==WHEEL and row["launch"]==pin
          and not row["formal"] and not row["lossless"] and owner.resolve().parent==E
          and read(owner/"exit_code")==0,"terminal")
    if stage=="242b":
        check(row["vs_a"]["matched"]==32 and row["pool"]==924 and row["widths"][0]==32,
              "integrated repeat failed")
    if stage=="244":
        check(row["pool"]==924 and row["transport"]=="threads","capacity or transport")
    print("verified",stage,owner.name,flush=True)


def main():
    check(E.name==ROOT and HERE.name.startswith("tw244-follow.") and Path.cwd()==HERE,"scope")
    identity=dict(pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                  stage=HERE.name,sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (E/"tw244-follow-claim.json").open("x") as f:
        json.dump(identity,f)
    print(json.dumps(identity),flush=True)
    name,pin,stage=JOBS[0]
    job=binding(name,pin,stage)
    launch=read(job/"identity.json")
    until=time.monotonic()+1200
    while not (job/"terminal.json").exists():
        check(not (job/"failure.json").exists() and time.monotonic()<until,"source incomplete")
        stat=Path("/proc")/str(launch["pid"])/"stat"
        if not stat.exists() or int(stat.read_text().rsplit(")",1)[1].split()[19])!=launch["ticks"]:
            check((job/"terminal.json").exists(),"lost source process")
            break
        time.sleep(8)
    completed(job,pin,stage)
    for name,pin,stage in JOBS[1:]:
        job=binding(name,pin,stage)
        check(not (E/("tw"+stage+"-claim.json")).exists() and
              not any((job/file).exists() for file in ("failure.json","terminal.json","identity.json")),"duplicate")
        with (job/"queue.log").open("x") as log:
            sp.run([sys.executable,"-B","control"+stage+".py","collect",pin],
                   cwd=job,stdout=log,stderr=sp.STDOUT,check=True)
        completed(job,pin,stage)


if __name__=="__main__":
    os.umask(0o077)
    main()

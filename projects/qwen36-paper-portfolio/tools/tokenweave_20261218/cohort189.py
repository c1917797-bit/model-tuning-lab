"""Read sealed S180 pairs once, with geometry recorded before any output comparison.

No device imports, no actions on MAIN, workers or the controller. An unknown
packet assignment is retained as unknown, never counted as a matched shape.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import sys
import time

from q64_audit import check, digest, read
from shapes188 import geometry
from roll187 import STAGES, interval, match_packets
from catalog187 import EXPECTED, packet_digest
from pair186 import KEY, WHEEL, audit

BOOT = "c8932133-701b-41a3-85ff-80c7036e788c"
WINDOW = "84e8219db11a5eb2b770e11da89266a96514b332edf1eb4e176170967ca1266c"
IDENTITY = dict(pid=2666495, ticks=718181062, launch=KEY)
STOP = "2026-12-26T09:03:02+00:00"


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        print(json.dumps(data, sort_keys=True, allow_nan=False), file=f)


def classify(a, b, offset, end):
    groups=[]
    for left,right in zip(a,b,strict=True):
        check(left["first"]==right["first"]==offset and
              left["request"]==right["request"] and offset<end,"unmatched packet")
        same=left["prefill"]==right["prefill"] and left["gap"]==right["gap"]
        n=min(32,end-offset)
        groups.append(dict(first=offset,count=n,prefill_equal=same,
                           all_steps_equal=left["steps"]==right["steps"],
                           first_counts=[x["prefill"][0][0] for x in (left,right)],
                           steps=[len(x["steps"]) for x in (left,right)]))
        offset+=n
    check(offset==end,"packet coverage")
    return groups


def attach(groups, changed, offset, end):
    ids=set(changed)
    check(len(changed)==len(ids) and all(offset<=j<end for j in ids),"unbound changes")
    if groups is None:
        return dict(unknown=sorted(ids),same=[],different=[],same_full=[],exceptions=[])
    same,different,full,exceptions=[],[],[],[]
    for p in groups:
        rows=sorted(ids.intersection(range(p["first"],p["first"]+p["count"])))
        (same if p["prefill_equal"] else different).extend(rows)
        if p["all_steps_equal"]:
            full.extend(rows)
        if rows or not p["prefill_equal"]:
            exceptions.append(dict(p,changed=len(rows)))
    check(set(same+different)==ids and len(same)+len(different)==len(ids),"coverage")
    return dict(unknown=[],same=same,different=different,same_full=full,exceptions=exceptions)


def inspect(job,packets,k,i,base):
    part=job/str(k)/f"part-{i:03d}"
    pin=digest(part/"results.sha256")
    start,end=interval(i)
    plan=read(part/"plan.json")
    hashes=packets[start//32:(end+31)//32]
    check(i>=20 and k in (32,64) and plan["index"]==i and plan["concurrency"]==32
          and plan["packets"]==hashes and plan["mode"]=="measure"
          and plan["wheel"]==WHEEL and plan["release"]==KEY,"plan")
    roots=[]
    for arm,sub in (("a","native"),("b","candidate")):
        owner,=job.parent.glob(f"tw180-q{k}-{i:03d}{arm}.*")
        check(owner.resolve(strict=True)==owner and read(owner/"exit_code")==0,"owner")
        root=owner/sub
        check(root.resolve(strict=True)==root,"root")
        bodies=[read(p/"REQUEST.json") for p in sorted(root.glob("batch-*"))]
        match_packets(bodies,hashes,end-start)
        roots.append(root)
    reason=None
    try:
        groups=classify(*(geometry(x) for x in roots),start+1483,end+1483)
    except ValueError as exc:
        if str(exc) not in ("ambiguous search","no unique packet alignment"):
            raise
        groups=None
        reason=str(exc)
    blind=base.with_suffix(".shapes.json")
    write(blind,dict(parts=groups,unknown=reason,receipt=pin,
                     logs=[digest(p/"server.stdout") for p in roots]))
    result=audit(job,k,i,pin)
    for arm,root in zip("AB",roots,strict=True):
        score=read(part/(arm+".score.json"))
        check(score["owner"]==root.parent.name and score["spec"]==plan["spec"],"service mismatch")
    result["geometry"]=attach(groups,result["different_ids"],start+1483,end+1483)
    result["shapes_sha"]=digest(blind)
    check(digest(part/"results.sha256")==pin,"changed")
    write(base.with_suffix(".result.json"),result)
    return dict(index=i,profile=k,result=digest(base.with_suffix(".result.json")),
                count=result["count"],changed=len(result["different_ids"]),
                same=len(result["geometry"]["same"]),unknown=reason,
                frozen_lost=result["frozen_lost"],diagnostics=result["diagnostic_ordinals"])


def controller(job):
    check(read(job/"identity.json")==IDENTITY and digest(job/"launch.sha256")==KEY,"identity")
    p=Path("/proc")/str(IDENTITY["pid"])
    try:
        stat=(p/"stat").read_text().rsplit(")",1)[1].split()
        return (int(stat[19])==IDENTITY["ticks"] and stat[0] not in ("X","Z") and
                p.stat().st_uid==os.getuid() and os.fsencode(job/"queue180.py") in
                (p/"cmdline").read_bytes().split(b"\0"))
    except (FileNotFoundError,ProcessLookupError):
        return False


def remaining(job):
    window=job.parent/"window.json"
    check(digest(window)==WINDOW and Path("/proc/sys/kernel/random/boot_id").read_text().strip()==BOOT,
          "lease binding")
    w=read(window)
    check(w["boot_id"]==BOOT and w["uid"]==os.getuid() and w["utc_stop"]==STOP,"clock")
    return min(datetime.fromisoformat(STOP).timestamp()-time.time(),
               w["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME))-180


def ready(job):
    result=set()
    with (job/"queue.log").open(errors="replace") as f:
        for line in f:
            if line.startswith("{") and line.endswith("\n"):
                try:
                    row=json.loads(line)
                except ValueError:
                    continue
                if row.get("event")=="paired":
                    key=(row["index"],row["profile"])
                    check(key not in result,"duplicate paired event")
                    result.add(key)
    return result


def watch(job, mapping, target, once):
    os.umask(0o077)
    check(job.name=="tw180-release.PXYluumt" and job.resolve(strict=True)==job and
          target.parent.resolve(strict=True)==target.parent and not target.exists() and target.parent==job.parent and
          target.name.startswith("tw189-"),"scope")
    packets=read(mapping)
    check(packet_digest(packets)==EXPECTED and len(packets)==439,"packet catalog")
    check(controller(job) and remaining(job)>60,"inactive")
    slots=[(i,k) for i in STAGES if i>=20 for k in (32,64)]
    target.mkdir(mode=0o700)
    ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
    write(target/"identity.json",dict(pid=os.getpid(),ticks=ticks,controller=IDENTITY,boot=BOOT))
    done=0
    while remaining(job)>60:
        alive=controller(job)
        seen=ready(job)
        check(set(slots[:len(seen)])==seen and len(seen)>=done,"noncontiguous events")
        while done<len(seen) and remaining(job)>60:
            i,k=slots[done]
            result=inspect(job,packets,k,i,target/f"q{k}-{i:03d}")
            done+=1
            print(json.dumps(dict(result,utc=datetime.now(timezone.utc).isoformat()),sort_keys=True),flush=True)
        if once or done==len(slots) or not alive or any((job/f).exists() for f in ("failure.json","terminal.json")):
            break
        time.sleep(20)
    write(target/"closed.json",dict(pairs=done,once=once,remaining_seconds=int(remaining(job))))


if __name__=="__main__":
    action,j,m,t=sys.argv[1:]
    check(action in ("check","watch"),"action")
    watch(Path(j),Path(m),Path(t),action=="check")

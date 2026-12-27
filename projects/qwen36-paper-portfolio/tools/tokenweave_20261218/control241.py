"""Four-rank post-graph workspace diagnostic."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from unittest.mock import patch
import control230 as parent
from bound235 import dispatch
from native176 import capacity,OPTION
from queue202 import check,digest,read,save
from order174 import compare,packets


q=parent.q
HERE=parent.HERE
OLD=q.E/"tw202-pairs.bound235.mTmLt88T"
PREV="44657b4c84fc82e6955dd76fd12fa7e508a6de74a2c94a196ab96a06566ad2fe"
REPORT=q.L/"tw235-review.OSykrJBx/result.json"
PROG=[sys.executable,"-B",str(HERE/"control241.py")]
KEY="mem241-64-"+HERE.name.split(".")[-1].lower()


def prior():
    check(digest(REPORT)=="5d3ce2aaf231b2331f7217e08669263e330fb88d5ee731c4df2e87e11438aa63"
          and digest(OLD/"launch.sha256")==PREV and read(OLD/"terminal.json")["matched"]==24,"source")
    result=[]
    for arm,run in zip(("a1","a2","b1"),read(REPORT)["runs"],strict=True):
        src=OLD/f"bound235-64-{arm}-mtmlt88t.json"
        check(digest(src)==run["audit"],"source pin")
        r=read(src)
        path=q.E/r["owner"]/("native" if arm.startswith("a") else "candidate")
        check(r["tree"]==q.runner.tree(path) and capacity(path,64)==(892 if arm=="b1" else 924),"pool")
        result.append(packets(path,64,r["client"]))
    return result


def overlay(env):
    site=HERE/"site"
    return dict(env,PYTHONPATH=str(site)+os.pathsep+env["PYTHONPATH"],
                VLLM_PLUGINS=env["VLLM_PLUGINS"]+",tw_memory241")


def counters(root):
    reports=[]
    for rank in range(4):
        head=json.loads((root/"q38_weave"/f"rank-{rank}.jsonl").read_text().splitlines()[0])
        pid=head["pid"]
        f=root/f"mem241-{pid}.jsonl"
        events=[json.loads(line) for line in f.read_bytes().splitlines()]
        check(len(events)>900 and [e["index"] for e in events]==list(range(len(events))),"sequence")
        snapshots=[e[key] for e in events for key in ("before","after")]
        total,={m["total"] for m in snapshots}
        check(total>0 and all(0<m["alloc"]<=m["peak"]<=m["reserved_peak"]<=total
              and 0<m["free"]<total for m in snapshots),"stats")
        other=max(total-m["free"]-m["reserved"] for m in snapshots)
        peak=max(m["peak"] for m in snapshots)
        reports.append(dict(rank=rank,pid=pid,events=len(events),total=total,sha=digest(f),
                       before=events[0]["before"],max_alloc=peak,
                       alloc_and_max_external=peak+other,external=other,
                       largest=max(e["n"] for e in events),min_free=min(m["free"] for m in snapshots),
                       max_reserved=max(m["reserved_peak"] for m in snapshots),
                       retries=max(m["retries"] for m in snapshots),oom=max(m["oom"] for m in snapshots)))
    check(len({x["pid"] for x in reports})==4,"workers")
    return reports


def arm(act,pin):
    a,a2,b=prior()
    t,plan,slot=parent.setup(64,"b1")
    deploy=q.runner.deployment(t)
    base=deploy.materialize
    orig=parent.entry
    verify=deploy.verify_stage
    def materialize(*args):
        path,argv,env,n=base(*args)
        return path,argv,overlay(env),n
    def entry(*args):
        record,env=orig(*args)
        check(OPTION not in record["argv"] and env["Q38_WEAVE_MODE"]=="measure","profile")
        return dict(record,probe_env_sha=q.score.q.sha_env(overlay(env)),transport="S241-memory"),overlay(env)
    def verify_probe(t,root,kind,env):
        release=dict(t.env,**deploy.overlay(t,root))
        check(env==overlay(release),"probe")
        return verify(t,root,kind,release)
    with patch.object(parent,"entry",entry),patch.object(deploy,"materialize",materialize), \
         patch.object(parent,"dispatch",dispatch),patch.object(parent,"name",lambda k,n:KEY):
        if act=="check":
            spec,_=entry(t,plan,slot,HERE,12345,pin,{})
            print(KEY,spec["probe_env_sha"])
            return
        if act=="run":
            return parent.run(64,"b1",pin)
        check(act=="audit","action")
        with patch.object(deploy,"verify_stage",verify_probe):
            result,c=parent.inspect(64,"b1",pin)
        root=q.E/result["owner"]/"candidate"
        pool=capacity(root,64)
        check(result["direct"]>0,"plugin coverage")
        data=(root/"server.stdout").read_text(errors="replace")
        check("weave-stream-workspace" not in data,"unexpected additive probe")
        markers=[json.loads(line.split("weave-post-guard241 ",1)[1])
                 for line in data.splitlines() if "weave-post-guard241 " in line]
        counts=counters(root)
        check(len(markers)==4 and {row["pid"] for row in markers}=={row["pid"] for row in counts}
              and all(row["probe"]==945<<20 and row["before"]>=953<<20 and
                      row["released"]>=row["during"] for row in markers),"post-graph receipt")
        print(json.dumps(dict(result,markers=markers,reference="post_graph_admission",vs_a=compare(a,c),vs_b=compare(b,c),
                              counters=counts,pool=pool,formal=False,lossless=False),sort_keys=True,allow_nan=False))


def main(act,pin,*args):
    check(HERE==q.HERE and HERE.name.startswith("tw202-pairs.mem241."),"scope")
    window=q.guard(pin)
    if act!="collect":
        check(act=="check" or args==("64",KEY),"job")
        return arm(act,pin)
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=window["utc_stop"],formal=False)
    save(q.E/"tw241-claim.json",ident)
    save(HERE/"identity.json",ident)
    try:
        q.PROGRAM=PROG
        q.take(pin,window,64,KEY,None)
        obj=json.loads(sp.check_output([*PROG,"audit",pin,"64",KEY],cwd=HERE,timeout=420))
        save(HERE/"result.json",obj)
        save(HERE/"terminal.json",dict(formal=False,lossless=False,matched=[obj["vs_a"]["matched"],obj["vs_b"]["matched"]]))
    except BaseException as e:
        save(HERE/"failure.json",dict(error=str(e)[:250]))
        raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])

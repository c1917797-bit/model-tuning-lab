"""One qualified TP4 arm under MAIN, or offline scoring of six closed arms.

The caller supplies the externally pinned qualification and the MAIN owner.
This module cannot create a qualification, take locks, or schedule another arm.
"""
import lease169 as lease
import json
import os
from pathlib import Path
import signal
import sys


import client160 as client
import stage160 as stage
from plan160 import score, tag, check, digest, read, save, profile


def deployment(t):
    if getattr(t,"unified",False) is True:
        import deploy183
        return deploy183
    return stage


def entry(t,plan,slot,owner,port,proof_sha):
    check(type(port) is int and 0<port<65536 and slot in plan["slots"],"slot")
    args=plan["runtime"]["common_server"]["argv_template"].copy()
    args[args.index("--port")+1]=str(port)
    check(profile(args,t.k)==plan["runtime"]["common_server"],"server")
    added={k:v.replace("{owner}",str(owner)) for k,v in slot["plugin_env"].items()}
    env=dict(t.env,**added)
    binding=stage.BIND[t.k] if deployment(t) is stage else tag(plan)
    return dict(schema="q38.paired.entry/v1",plan=binding,slot=slot,owner=owner.name,
                port=port,argv=args,environment_sha=score.q.sha_env(env),
                profiling=False,qualification=proof_sha),env


def tree(root):
    # MAIN signs the top-level logs only. Bind the entire nested client & server
    # directory to stdout before MAIN closes its own list.
    files={}
    for path in sorted(root.rglob("*")):
        check(not path.is_symlink() and (path.is_file() or path.is_dir()),"unsafe file")
        if path.is_file():
            files[path.relative_to(root).as_posix()]=digest(path)
    check("ENTRY_PLAN.json" in files and "client/CLIENT_RESULT.json" in files,"missing files")
    return tag(files)


def identity(proc):
    check(proc.poll() is None,"server exited")
    birth=int(Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")",1)[1].split()[19])
    return dict(pid=proc.pid,start_ticks=birth)


def serve(t,root,argv,env,port,measure):
    proc=None
    def abort(*_):
        raise SystemExit(124)
    old=signal.signal(signal.SIGTERM,abort)
    try:
        proc=t.h.start(argv,env,root)
        pid=identity(proc)
        save(root/"pid.json",pid)
        t.h.ready(proc,f"http://127.0.0.1:{port}")
        check(identity(proc)==pid,"server start")
        measure()
        check(identity(proc)==pid,"server changed")
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        try:
            if proc is not None:
                t.h.stop(proc,root)
        finally:
            signal.signal(signal.SIGTERM,old)
    check(proc.returncode==0 and read(root/"cleanup.json")==dict(pid=pid["pid"],server_exit=0),
          "cleanup")


def run(t,folder,proof,stamp,key):
    plan=client.qualification(t,folder,proof,stamp)
    slot,=[s for s in plan["slots"] if s["key"]==key]
    owner=t.h.owner_dir()
    check(owner.name.startswith("tw-"+key+".")
          and not any((owner/x).exists() for x in ("native","candidate")),"MAIN slot")
    scope,now,left=lease.live(t,owner)
    check(left>1890,"insufficient window")
    until=now+min(1710,left-100)
    port=t.h.open_port()
    root,argv,env,_=deployment(t).materialize(t,plan,slot,owner,port)
    record,expected=entry(t,plan,slot,owner,port,stamp)
    check(record["argv"]==argv and env==expected,"deployment")
    save(root/"ENTRY_PLAN.json",dict(record,main=scope))
    serve(t,root,argv,env,port,lambda:client.capture(
          t,folder,proof,stamp,slot,root,port,until,env))
    print("PAIR_TREE",tree(root),flush=True)


def check_client(result,slot,stamp):
    check(result["schema"]=="qwen38.c32.client-result/v1" and result["intent"]=="paired"
          and result["round_id"]==slot["round"] and result["binding"]==slot["common"]
          and result["qualification"]==stamp and result["diagnostic_only"] is False
          and result["error"] is None,"client binding")


def inspect(t,plan,slot,owner,stamp):
    check(owner.resolve(strict=True)==owner and
          owner.name.startswith("tw-"+slot["key"]+"."),"wrong run")
    scope=lease.closed(t,owner)
    score.qa.closed(owner)
    check(any(line==digest(owner/"stdout.log")+"  stdout.log"
              for line in (owner/"SHA256SUMS").read_text().splitlines()),"unbound stdout")
    role,other=("native","candidate") if slot["arm"]=="A" else ("candidate","native")
    root=owner/role
    check(root.resolve(strict=True)==root and not (owner/other).exists(),"role")
    stamp_tree=tree(root)
    lines=[x for x in (owner/"stdout.log").read_text().splitlines() if x.startswith("PAIR_TREE")]
    check(lines==["PAIR_TREE "+stamp_tree],"incomplete or modified evidence")
    record=read(root/"ENTRY_PLAN.json")
    expected,env=entry(t,plan,slot,owner,record["port"],stamp)
    check(record==dict(expected,main=scope),"entry")
    deployment(t).verify_stage(t,root,slot["arm"],env)
    pid=read(root/"pid.json")
    check(pid["start_ticks"]>0 and read(root/"cleanup.json")==dict(pid=pid["pid"],server_exit=0),
          "server exit")
    check_client(read(root/"client/CLIENT_RESULT.json"),slot,stamp)
    stats,raw=score.readback(t,root,slot["arm"],unified=deployment(t) is not stage)
    check(tree(root)==stamp_tree,"files changed")
    item=dict(profile=t.k,round=slot["round"],arm=slot["arm"],owner=owner.name,
              receipt=stats["client_sha256"],tree=stamp_tree,protocol=slot["common"],main=scope,
              inputs=plan["request"]["inputs"]["sha256"],base_env=plan["runtime"]["base_env_sha"],
              argv=tag(profile(record["argv"],t.k)),wheel=(slot["wheel"] or {}).get("sha256"),
              output_tokens=score.TOTAL,eligible=True,diagnostic=False,**stats)
    return item,raw


def report(t,folder,proof,stamp,owners):
    plan=client.qualification(t,folder,proof,stamp)
    check(len(set(owners))==len(owners)==6,"six distinct owners")
    pairs=[]
    comparisons=[]
    for j in (0,2,4):
        (a,aa),(b,bb)=[inspect(t,plan,plan["slots"][n],owners[n],stamp) for n in (j,j+1)]
        check(a["warm_apc"]==b["warm_apc"],"warmup cache mismatch")
        pairs.append((a,b))
        comparisons.append(score.qa.compare_streams(t.h.KEYS,aa,bb))
    return dict(score.three(pairs,unified=deployment(t) is not stage),pairs=pairs,free_schedule=comparisons,qualification=stamp,
                timing_only=True)


if __name__=="__main__":
    action,d,k,folder,proof,stamp,*args=sys.argv[1:]
    os.umask(0o077)
    t=score.context(Path(d).resolve(strict=True),int(k))
    t.unified=action in ("run-unified","report-unified")
    if t.unified:
        action=action.removesuffix("-unified")
    base=t,Path(folder),Path(proof),stamp
    if action=="run":
        key,=args
        run(*base,key)
    else:
        check(action=="report","action")
        print(json.dumps(report(*base,list(map(Path,args))),sort_keys=True,allow_nan=False))

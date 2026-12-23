"""Q32-only quality on the archived S26 deployment, using the original S57 wave."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from hashlib import sha256
import json
import os
import shutil
import subprocess
import sys
import wheel150 as release
import smoke57 as s
from smoke57 import need, pin
import score57 as grade

HERE=Path(__file__).resolve().parent
S26="f633df0fafdc2393b9c0009509c77ee642fdaef9b7b2543e83fd918aa3cb18fd"
COVER="70c0535a210249fc4c329f594de5a0aa6944d5d1aaa939ca039fc3b36c4c5a81"
A="b91376e42ced255768a784709990295bbe18f7a5c87e77c1b16f7b06dd3a64a0"
B=release.SITES[32][1]
WHEEL="116e451275a13d428d432ca9e2c525fcfaf3251c969cc64efb4655f58d0c89e1"
PACK="tw150-plugins.Aw2IJh4X"


def check_perf(x,c):
    need(not x["formal_comparison"] and x["measured_exact"]==22 and
         c["mode"]=="measure" and c["owner"]==release.SITES[32][0] and
         c["direct_calls"]==13440 and c["completed_steps"]==c["mandatory_steps"]==70,
         "S26 coverage")
    for a in ("A","B"):
        side=x[a]
        need(abs(side["output_tok_s"]*side["wall_s"]-16384)<1.e-6 and
             side["measured_steps"]>0, "fixed volume")
    need(x["B"]["output_tok_s"]>=1.10*x["A"]["output_tok_s"],"10% trigger")


def setup(d):
    pin(Path(s.__file__).resolve(),grade.SOURCE)
    pin(Path(grade.__file__).resolve(),"20ff261b678e30649b496eeb7b8f8b622d50b307173c815f7e18b2ac8934adb5")
    check_perf(json.loads(pin(d/"tw26c32/tw26-cm.json",S26)),
               json.loads(pin(d/"tw26c32/tw26-cm-coverage.json",COVER)))
    b,files=release.payload(d,32)
    a=json.loads(pin(d.parent/"ppas-q32-A-probe02.zpMY6PPS/native/ENTRY_PLAN.json",A))
    wheel=pin(d/PACK/"wheels/q38_weave-0.1-32-py3-none-any.whl",WHEEL)
    need(release.wheel(files,32)==wheel, "wheel")
    installed=d/PACK/"site32"
    for name,data in files.items():
        pin(installed/name,sha256(data).hexdigest())
    # Reuse the transport and process lifecycle. No Q64 plugin or argv is staged.
    site=d/"tw38-oracle.PYEzbwtI"/"site"
    pin(site/"q64_live.py","c3eee4577cc272ca7d73d13637fb1a01c12f89930b204293e3ea6611b3d3a9d8")
    pin(site/"q64_audit.py","6dc3816af77b09a9f1fd21a724e68e11c7f5b65450fa159c93bb6a7cf15bd303")
    sys.path.insert(0,str(site))
    import q64_live as q
    need(q.HERE==site and Path(q.audit.__file__)==site/"q64_audit.py","transport")
    ctx=q.setup(d/"pressure02",d/"natural-q64.QArrOr70"/"private"/"frozen.json")
    need(ctx.scope==d.parent and q.sha_env(ctx.env)==ctx.env_sha==a["base_env_sha"]==b["base_env_sha"]
         and not a.get("plugin_env") and not a.get("plugin_hashes"), "native environment")
    f,wire,batch=s.waves(d)
    need(ctx.h.ALIAS=="qwen38-27b" and all(i["prompt_tokens"]+2048<=33280 for i,_ in batch[0]),
         "Q32 quality context")
    t=SimpleNamespace(q=q,ctx=ctx,h=ctx.h,f=f,wire=wire,batch=batch,old=b,native=a,
                      files=files,installed=installed)
    need(command(a,b["port"])==b["argv"] and b["spec"]==q.plugin("measure"),"same argv")
    return t


def command(a,port):
    args=list(a["argv"])
    p=args.index("--port")+1
    need(type(port) is int and 0<port<65536 and args[p]==str(a["port"]) and
         args[args.index("--max-model-len")+1]=="33280","native Q32")
    args[p]=str(port)
    return args


def additions(t,root):
    return dict(PYTHONPATH=str(root/"site"),Q38_WEAVE_DIR=str(root/"q38_weave"),
                Q38_WEAVE_MODE="measure",VLLM_PLUGINS=t.h.BASE+",q38_weave")


def make(t,arm,root,port):
    need(arm in s.ROLES, "arm")
    cfg=additions(t,root) if arm=="B" else {}
    files={Path("site")/p:sha256(data).hexdigest() for p,data in t.files.items()} if cfg else {}
    p=dict(arm=arm,argv=command(t.native,port),port=port,base_env_sha=t.ctx.env_sha,
           plugin_env=cfg,plugin_hashes=t.old["plugin_hashes"] if cfg else {},
           wave=s.FROZEN,quality=s.READY,original_a=A,original_b=B,performance=S26,
           common_window=t.q.common(t.ctx,port)["window_sha"],formal=False,profiling=False,
           wheel=WHEEL if cfg else None)
    return p,files


def stage(t,h,root,spec):
    need(spec==t.old["spec"] and h is t.h,"spec")
    (root/"site").mkdir(mode=0o700)
    (root/"q38_weave").mkdir(mode=0o700)
    for name,data in t.files.items():
        dest=root/"site"/name
        dest.parent.mkdir(exist_ok=True,mode=0o700)
        with dest.open("xb") as f:
            f.write(pin(t.installed/name,sha256(data).hexdigest()))
    return additions(t,root),t.old["plugin_hashes"]


def check_workers(t,root):
    import re
    log="\n".join((root/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
    folder=root/"q38_weave"
    pids=[]
    steps=None
    proj=[]
    for i in range(4):
        head,bound,*events=map(json.loads,(folder/"vtc22"/f"vtc22-{i}.jsonl").read_bytes().splitlines())
        pid=head["pid"]
        need(head["event"]=="init" and head["mode"]=="measure" and head["rank"]==head["logical"]==i
             and head["physical"]==i+2 and head["sha"]==t.old["plugin_hashes"]["vtc22.py"]
             and re.search(r"Worker_TP%d pid=%d\b"%(i,pid),log) and
             bound==dict(event="bound",rank=i,layers=[j for j in range(64) if j%4!=3]),"worker")
        pids.append(pid)
        for j,e in enumerate(events,1):
            need(e["event"]=="mixed" and e["rank"]==i and e["step"]==j and not e["failed"] and
                 len(e["hits"])+sum(e["fallback"].values())==48,"bad mixed event")
        result=[(e["scheduled"],e["hits"],e["fallback"]) for e in events]
        need(steps is None or steps==result,"cross-rank events")
        steps=result
        path=folder/f"rank-{i}.jsonl"
        if path.exists():
            meta,first=map(json.loads,path.read_bytes().splitlines())
            need(meta["pid"]==pid and meta["rank"]==i and meta["physical"]==i+2 and
                 meta["source"]==t.old["plugin_hashes"]["tw_live.py"] and
                 first["calls"]==63 and first["step"]==1,"projection")
            proj.append(first["n"])
    need(len(set(pids))==4 and (not proj or len(proj)==4 and len(set(proj))==1),"rank coverage")
    return dict(pids=pids,mixed_events=len(steps),direct_calls=4*sum(len(x[1]) for x in steps),
                projection_rows=proj,scored_case_attribution=False)


def evaluate(d,t,arm,owner):
    t.q.audit.check_list(owner,HERE/(owner.name+".evidence"),full=True)
    plan,stats,rows=s.reopen(t,arm,owner)
    hits=check_workers(t,owner/"candidate") if arm=="B" else None
    f=t.f
    m=f.json_file(f.READY)
    gold=f.gold_sources(m)
    post=t.wire.planner.S.S
    need(f.ref(post.__file__)==m["sources"]["postprocess"],"frozen grader")
    labels=[]
    digests=[]
    for (item,body),response in zip(t.batch[0],rows,strict=True):
        ids,text,eos=t.wire.planner.S.completion(response["record"],item["task"],
                  {"id":item["id"],"prompt_token_ids":body["prompt"]},m["alias"])
        digests.append(sha256(t.wire.C.canonical(ids)).hexdigest())
        if item["score_frozen_smoke"]:
            labels.append((item,ids,text,eos))
    need([v[0]["ordinal"] for v in labels]==[0,1,1319,1320,1483,1484],"frozen sample")
    env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES="",TORCH_DEVICE_BACKEND_AUTOLOAD="0",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    out=subprocess.check_output([plan["argv"][0],"-B",grade.__file__,"decode",str(d)],
            input=json.dumps([y[1] for y in labels]),text=True,timeout=160,env=env)
    need(json.loads(out.strip().splitlines()[-1])==[v[2] for v in labels],"decode")
    import score142
    timed,capsule,suite=score142.he_suite(d,f,m)
    scored=[]
    for item,ids,text,eos in labels:
        outcome=None
        missing=False
        if item["task"]=="HumanEval":
            case=suite[item["id"]]
            comp=post.human_eval_completion(text,case["prompt"])["completion"]
            outcome=timed.evaluate(capsule,timed.compose(case,comp))["outcome"]
            need(outcome in ("passed","failed","timed_out"),"inconclusive protected test")
            ok=outcome=="passed"
        else:
            g=f.grade(item,text,gold,post)
            ok=g["correct"]
            missing=g["prediction"] is None if item["task"]=="MMLU" else g["answer"]==post.gsm_module().INVALID_ANS
        scored.append(dict(ordinal=item["ordinal"],task=item["task"],correct=ok,missing=missing,
            length=len(ids),finish=eos["finish_reason"],protected=outcome,
            digest=sha256(t.wire.C.canonical(ids)).hexdigest()))
    return dict(owner=owner.name,arm=arm,plan=t.q.digest(owner/s.ROLES[arm]/"ENTRY_PLAN.json"),
                wave=s.FROZEN,hits=hits,scored=scored,digests=digests,requests=stats["requests"],
                output=stats["output_tokens"],formal=False,full=False,lossless=False)


def main():
    action,base,*args=sys.argv[1:]
    d=Path(base).resolve(strict=True)
    t=setup(d)
    with patch.object(s,"make",make),patch.object(t.ctx.mp,"stage",lambda *a:stage(t,*a)):
        if action=="plan":
            a=make(t,"A",Path("/plan/native"),1)[0]
            b=make(t,"B",Path("/plan/candidate"),1)[0]
            need(a["argv"]==b["argv"] and not a["plugin_env"] and b["plugin_env"] and
                 additions(t,d.parent/release.SITES[32][0]/"candidate")==t.old["plugin_env"],"stack")
            return dict(wave=s.FROZEN,wheel=WHEEL,base_env=a["base_env_sha"],argv=a["argv"],
                        plugin_hashes=b["plugin_hashes"],formal=False)
        arm=args[0]
        need(arm in s.ROLES,"arm")
        if action=="run":
            s.run(t,arm)
            return
        need(action=="audit" and len(args)==2,"command")
        return evaluate(d,t,arm,Path(args[1]))


if __name__=="__main__":
    result=main()
    if result is not None:
        print(json.dumps(result,sort_keys=True,allow_nan=False))

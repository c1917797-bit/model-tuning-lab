"""Audit one S57 service, re-decode on the matching tokenizer, and score frozen smoke.

Run only on yyp, using the original timed worker for the two HumanEval cases.
The worker checks the kernel boundary before it receives any generated program.
Only aggregate results and frozen case ordinals leave the service directory.
"""
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import smoke57 as s
from smoke57 import pin, need
import he57 as h

STAGE="tw57-smoke.ATHyNeBk"
PHASE="tw57-he.mXoO130t"
RUNNER="08da97a7a4a4fb08d148a234868ed0ebb225c0ac1ddc8ab3d426a604a1c8f42b"
RUNTIME="e00174235cf1ae5c270656142fd79ce1260033f3eee6fd47b439e0db9187497a"
QUALIFIED="da1448b2cba7ed223d0a4c431598cf25698347c9a902239f3b419bee53053b9f"
SOURCE="50a6c565d44feb776ce3123bc3f62a66cfd56d957b4809ba647732edf77e38fe"


def decoder(d):
    """In the installed image. No service is launched and no device is used."""
    from transformers import AutoTokenizer
    f,w,_=s.waves(d)
    m=f.json_file(f.READY)
    for it in f.json_file(f.check(m["tokenizer_compatibility"]))["release"]["target_assets"].values():
        f.check({k:v for k,v in it.items() if k!="raw_path"})
    tok=AutoTokenizer.from_pretrained(m["model_path"],local_files_only=True,trust_remote_code=False)
    rows=json.load(sys.stdin)
    need(len(rows)==6 and all(0<len(x)<=2048 for x in rows),"decoder scope")
    decoded=[w.planner.S.D.decode(tok,ids) for ids in rows]
    print(json.dumps(decoded,allow_nan=False))


def scorer(d):
    u=d.parent.parent/"qwen38-v030-quality-full-ready.ERGCUUjW"
    phase=d/PHASE
    pin(phase/"he57.py",RUNNER)
    pin(Path(h.__file__).resolve(),RUNNER)
    record=json.loads(pin(phase/"fixture.runtime",RUNTIME))
    stamp=json.loads(pin(phase/"fixture.json",QUALIFIED))
    timed,_,(_,capsule,_,suite,_)=h.runtime(u)
    from score_humaneval_full_local import verify_timing
    need(record["current"]==h.CURRENT and record["source"]==RUNNER and record["worker"]==timed.WORKER_SHA
         and record["report"]==verify_timing(phase/"fixture.json") and record["fixtures_only"]
         and stamp["whole_suite_matched"]==164 and stamp["status"]=="PASS", "runtime requalification")
    return timed,capsule,{case["task_id"]:case for case in suite}


def workers(d,owner,plan):
    root=owner/"candidate"
    folder=root/"q38_weave"
    tools=d/"tw53-timing.IG1UuPCn"
    work=d/"tw38-oracle.PYEzbwtI"
    pin(tools/"measure41.py","89833f4aabef968254a40184af6ac5fbf5ee6f059fc3df417d2f92397e9fa682")
    pin(work/"proof38.py","82a667c244ccdb4c5e8266ba707790cb3e5f2f6ccd1ce3ba98e9463f87ed1983")
    sys.path[:0]=[str(tools),str(work),str(d/"tw22paper")]
    import measure41 as reader
    pids=[]
    # Retain the shape guard and distinguish a loaded site from a hit.
    import vtc22_coverage as coverage
    pin(Path(coverage.__file__).resolve(),"5a92ed2a9d703891aa7a68c85611062672d7d1e823eda7f5a76ef9f54a74cfb3")
    need(set(plan["plugin_hashes"])==set(coverage.SITE), "site inventory")
    coverage.SITE=dict(plan["plugin_hashes"])
    coverage.REASONS=coverage.REASONS|{"capture","no_builder","stale","layout","unverified_shape"}
    log="\n".join((root/("server."+k)).read_text(errors="replace") for k in ("stdout","stderr"))
    candidates,selected,replay,mixed,classes=coverage.frames(log)
    need(not replay, "unresolved replay")
    common=None
    for i in range(4):
        path=folder/"vtc22"/f"vtc22-{i}.jsonl"
        blob=coverage.blob(path)
        v=coverage.rows(blob)[0]
        events=coverage.check_worker(blob,i,"measure",v["pid"])
        need(common is None or events==common,"rank execution drift")
        common=events
        pids.append(v["pid"])
        path=folder/f"rank-{i}.jsonl"
        if not selected:
            need(not path.exists() and not path.is_symlink(),"unexpected projection")
            continue
        head,proj=coverage.rows(coverage.blob(path))
        need(head["rank"]==i and head["physical"]==i+2 and head["pid"]==v["pid"]
             and head["verify"] is False
             and head["core"]==plan["plugin_hashes"]["tw_lean.py"]
             and head["reference"]==plan["plugin_hashes"]["tw_stream.py"]
             and head["capture"]==plan["plugin_hashes"]["tw_capture.py"]
             and head["source"]==plan["plugin_hashes"]["tw_live.py"],"rank provenance")
        need(proj["calls"]==63 and proj["step"]==1 and proj["n"]==selected[0],
             "first eligible projection")
    steps=coverage.align(candidates,common)
    resident=reader.resident(owner,pids)
    direct=4*sum(len(r["hits"]) for r in common)
    return dict(resident=sum(r["exact_roundtrips"] for r in resident),ranks=len(pids),
                first_projection_rows=selected[0] if selected else None,engine_classes=classes,
                mixed=mixed,vtc_steps=steps,vtc_direct_calls=direct,
                vtc_unverified_shape=4*sum(r["fallback"].get("unverified_shape",0) for r in common),
                mixed_path_observed=bool(selected and direct),full_projection_trace=False)


def checked_owner(d,t,arm):
    stage=d/STAGE
    pin(stage/"smoke57.py",SOURCE)
    pin(Path(s.__file__).resolve(),SOURCE)
    owners=list(d.parent.glob("tw57-q1"+arm.lower()+".*"))
    need(len(owners)==1,"one closed owner")
    owner=owners[0]
    doc=json.loads((stage/(arm+".json")).read_bytes())
    need(doc["count"]==doc["inflight"]==32 and doc["arm"]==arm and doc["score_cases"]==6
         and doc["wave"]==s.FROZEN,"phase receipt")
    t.q.audit.check_list(owner,stage/(owner.name+".evidence"),full=True)
    plan,stats,rows=s.reopen(t,arm,owner)
    need(doc["output"]==stats["output_tokens"],"raw output count")
    return owner,plan,stats,rows


def collect(d,arm):
    t=s.setup(d)
    owner,plan,stats,rows=checked_owner(d,t,arm)
    coverage=None
    if arm=="B":
        # Site and oracle ship different same-named modules. Isolate their
        # imports so each original file hash is checked in its own context.
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"workers",str(d),str(owner)]
        proc=subprocess.run(cmd,input=json.dumps(plan),text=True,check=True,
                            stdout=subprocess.PIPE,timeout=90)
        coverage=json.loads(proc.stdout)
    f=t.f
    m=f.json_file(f.READY)
    gold=f.gold_sources(m)
    post=t.wire.planner.S.S
    need(f.ref(post.__file__)==m["sources"]["postprocess"],"grading source")
    answers=[]
    for (item,body),row in zip(t.batch[0],rows,strict=True):
        if not item["score_frozen_smoke"]:
            continue
        ids,text,eos=t.wire.planner.S.completion(row["record"],item["task"],
               {"id":item["id"],"prompt_token_ids":body["prompt"]},m["alias"])
        answers.append((item,ids,text,eos))
    need(len(answers)==6,"frozen cases")
    env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES="",TORCH_DEVICE_BACKEND_AUTOLOAD="0",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    cmd=[plan["argv"][0],"-B",str(Path(__file__).resolve()),"decode",str(d)]
    proc=subprocess.run(cmd,input=json.dumps([y[1] for y in answers]),timeout=165,
                        text=True,stdout=subprocess.PIPE,env=env,check=True)
    decoded=json.loads(proc.stdout.strip().splitlines()[-1])
    need(len(decoded)==6 and all(y[2]==value for y,value in zip(answers,decoded)),"tokenizer mismatch")
    timed,capsule,suite=scorer(d)
    bundle={line["task_id"]:line for line in (json.loads(row) for row in gzip.decompress(
        f.check(m["source_protocols"]["human_eval_official_data"]).read_bytes()).splitlines())}
    results=[]
    for (item,ids,_,eos),text in zip(answers,decoded):
        task=item["task"]
        if task=="HumanEval":
            key=item["id"]
            need(key in ("HumanEval/0","HumanEval/1") and suite[key]==bundle[key],"exact smoke case")
            completion=post.human_eval_completion(text,suite[key]["prompt"])["completion"]
            grade=timed.evaluate(capsule,timed.compose(suite[key],completion))
            outcome=grade["outcome"]
            need(outcome in ("passed","failed","timed_out"), "inconclusive protected test")
            correct=outcome=="passed"
        else:
            correct=f.grade(item,text,gold,post)["correct"]
            outcome=None
        need(type(correct) is bool,"non-boolean grade")
        results.append(dict(ordinal=item["ordinal"],task=task,correct=correct,
                            protected=outcome,length=len(ids),finish=eos["finish_reason"]))
    need(len(results)==6 and len({r["ordinal"] for r in results})==6,"coverage")
    return dict(owner=owner.name,arm=arm,wave=s.FROZEN,requests=32,score_cases=6,
                entry=t.q.digest(owner/s.ROLES[arm]/"ENTRY_PLAN.json"),
                owner_list=t.q.digest(d/STAGE/(owner.name+".evidence")),
                output=stats["output_tokens"],hits=coverage,scored=results,
                formal=False,full=False,performance_credit=False)


def compare(a,b):
    need(a["arm"]=="A" and b["arm"]=="B" and a["wave"]==b["wave"]==s.FROZEN
         and a["hits"] is None and b["hits"]["resident"]==692 and b["hits"]["ranks"]==4,
         "unmatched treatments")
    exact={"GSM8K":{0,1},"HumanEval":{1319,1320},"MMLU":{1483,1484}}
    need(set(s.SCORED)==set(exact),"scored tasks")
    for x in (a,b):
        need(x["owner"].startswith("tw57-q1"+x["arm"].lower()+".")
             and x["requests"]==32 and x["score_cases"]==len(x["scored"])==6
             and all(type(r["ordinal"]) is int and r["ordinal"] in exact.get(r["task"],())
                     for r in x["scored"]), "frozen wave or owner drift")
    out={}
    for task in s.SCORED:
        def grades(side):
            items=[r for r in side["scored"] if r["task"]==task]
            need(len(items)==2 and len({r["ordinal"] for r in items})==2
                 and all(type(r["correct"]) is bool for r in items),"two per task")
            return {r["ordinal"]:r["correct"] for r in items}
        p,q=grades(a),grades(b)
        need(p.keys()==q.keys(),"different case sets")
        x,y=sum(p.values()),sum(q.values())
        lost=sorted(k for k in p if p[k] and not q[k])
        out[task]=dict(correct=[x,y],n=2,loss_pp=50*(x-y),
                       relative_loss_pct=100*(x-y)/x if x else None,
                       right_to_wrong=lost,non_regression=y>=x and not lost)
    return dict(tasks=out,smoke_only=True,all_tasks_preserved=all(v["non_regression"] for v in out.values()),
                formal=False,lossless=False,full=False)


if __name__=="__main__":
    action=sys.argv[1]
    if action=="workers":
        print(json.dumps(workers(Path(sys.argv[2]),Path(sys.argv[3]),json.load(sys.stdin))))
    elif action=="decode":
        decoder(Path(sys.argv[2]))
    else:
        if action=="compare":
            result=compare(*(json.loads(Path(p).read_bytes()) for p in sys.argv[2:4]))
        else:
            need(action=="collect" and sys.argv[3] in s.ROLES, "command")
            result=collect(Path(sys.argv[2]).resolve(strict=True),sys.argv[3])
        print(json.dumps(result,sort_keys=True,allow_nan=False))

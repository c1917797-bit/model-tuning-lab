"""Audit S150 mixed-batch outcomes against the same 32 S57 bodies, on yyp.
No new model or generated code execution. No credit toward frozen serial totals.
"""
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import sys,json,os,subprocess as sp

X="tw150-q32.EerJ5POh"
SELECT=(0,1,1319,1320,1483,1484)
PRIOR="51ef3d9aa1415adbf60da00a3e1cd9aed24857dcdaf87c5f7b420208b633fc37"

def need(ok,msg):
    if not ok:
        raise ValueError(msg)

def pinned(p,expected):
    need(p.resolve(strict=True)==p and sha256(p.read_bytes()).hexdigest()==expected,"file binding")
    return json.loads(p.read_bytes())

def first(a,b):
    return next((i for i,(l,r) in enumerate(zip(a,b),1) if l!=r),
                min(len(a),len(b))+1 if len(a)!=len(b) else None)

def geometry(rows,seq):
    need(rows and [x[0] for x in rows]==list(range(len(rows))),"complete step log")
    context=[r for r in rows if r[1]]
    need(context==rows[:4] and sum(c for _,_,c,_,_ in context)==sum(x["prompt"] for x in seq)
         and all(p+c>0 and bool(p)==bool(c) and bool(g)==bool(b) and b<=g<=2*b
                 for _,p,c,b,g in context),"prefill coverage")
    need(context[0][1]==1 and context[0][3:]==[0,0] and context[1][3]==1
         and all(b and p for _,p,_,b,_ in context[1:]),"startup wave")
    match=[x["i"] for x in seq if x["prompt"]==context[0][2]]
    need(len(match)==1,"ambiguous first prompt")
    return dict(first_if_uncached=match[0],iterations=len(rows),context=context)

def read_side(d,k):
    x=d/X
    need(sha256((x/"launch.sha256").read_bytes()).hexdigest()==
         "21080dd8d7c9f09687e35cd14589b36cc4f2eff3dd312e9c3d899161823e383b","manifest")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=x,check=True)
    sys.path.insert(0,str(x))
    import smoke150 as dep, smoke57 as s, score57, launch150 as decision, score142
    prev=pinned(d/"tw147-bg57.JhDAxmIh/result.json",PRIOR)
    old={r["ordinal"]:r for r in prev["rows"]}
    need(len(old)==26 and not set(old).intersection(SELECT),"background identity")
    docs=[json.loads((x/(arm+".json")).read_bytes()) for arm in "AB"]
    need(decision.pair(*docs)==pinned(x/"compare.json",
         "7467b95ab08a17929d18966c9314ebe054fd4814a9f4aec5e8d9a6c8ea23774c"),"score")
    t=dep.setup(d) if k==32 else s.setup(d)
    m=t.f.json_file(t.f.READY)
    gold=t.f.gold_sources(m)
    post=t.wire.planner.S.S
    need(t.f.ref(post.__file__)==m["sources"]["postprocess"],"postprocess")
    out={}
    for j,arm in enumerate("AB"):
        doc=docs[j]
        if k==32:
            owner=d.parent/doc["owner"]
            t.q.audit.check_list(owner,x/(owner.name+".evidence"),full=True)
            with patch.object(s,"make",dep.make):
                plan,stats,recs=s.reopen(t,arm,owner)
            refs=dict(owner=owner.name,entry=t.q.digest(owner/s.ROLES[arm]/"ENTRY_PLAN.json"))
            need(doc["plan"]==refs["entry"],"S150 entry")
            if arm=="B":
                refs["worker"]=dep.check_workers(t,owner/"candidate")
                need(refs["worker"]==doc["hits"] and refs["worker"]["direct_calls"]==576,"hits")
        else:
            owner,plan,stats,recs=score57.checked_owner(d,t,arm)
            refs=prev["refs"][arm]
            need(owner.name==refs["owner"] and refs["entry"]==
                 t.q.digest(owner/s.ROLES[arm]/"ENTRY_PLAN.json"),"S57 entry")
        need(len(recs)==stats["requests"]==stats["peak_client_inflight"]==32,"32 simultaneous")
        seq=[]
        decoded=[]
        for z,((row,body),response) in enumerate(zip(t.batch[0],recs,strict=True)):
            s.check_body(row,body)
            i=row["ordinal"]
            task=row["task"]
            ids,txt,why=t.wire.planner.S.completion(response["record"],task,
                dict(id=row["id"],prompt_token_ids=body["prompt"]),m["alias"])
            digest=sha256(t.wire.C.canonical(ids)).hexdigest()
            need(ids and why["finish_reason"]=="stop" and
                 (i in SELECT)==row["score_frozen_smoke"],"score or stop")
            if k==32:
                need(digest==doc["digests"][z],"digest")
            elif i not in SELECT:
                need(digest==old[i]["arms"][j]["digest"] and old[i]["task"]==task,"S57 background")
            if task=="HumanEval":
                # Bind to the original isolated verdict by task identity, prompt and the complete IDs.
                if i in SELECT:
                    g,=[v for v in doc["scored"] if v["ordinal"]==i]
                else:
                    g=old[i]["arms"][j]
                need(g["digest"]==digest and g["protected"] in ("passed","failed","timed_out")
                     and g["correct"]==(g["protected"]=="passed"),"need fresh protected grade")
                correct=g["correct"]
                missing=False
            else:
                g=t.f.grade(row,txt,gold,post)
                correct=g["correct"]
                missing=g["prediction"] is None if task=="MMLU" else g["answer"]==post.gsm_module().INVALID_ANS
            if (k==32 and i in SELECT) or (k==64 and i not in SELECT):
                ref=next(v for v in doc["scored"] if v["ordinal"]==i) if k==32 else old[i]["arms"][j]
                need((correct,missing)==(ref["correct"],ref["missing"]),"grade changed")
            decoded.append(txt)
            seq.append(dict(i=i,prompt=len(body["prompt"]),task=task,body=t.wire.C.digest(body),ids=ids,correct=correct,missing=missing))
        env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES="",TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                 HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        text=sp.check_output([plan["argv"][0],"-B",score142.__file__,"decode",str(d)],
             input=json.dumps([y["ids"] for y in seq]),text=True,timeout=185,env=env)
        need(json.loads(text.strip().splitlines()[-1])==decoded,"decoder")
        from risk138 import PAT
        root=owner/s.ROLES[arm]
        log="\n".join((root/("server."+ext)).read_text(errors="replace") for ext in ("stdout","stderr"))
        refs["layout"]=geometry([list(map(int,r)) for r in PAT.findall(log)],seq)
        if k==32 and arm=="B":
            counts=[c+g for _,_,c,_,g in refs["layout"]["context"][1:]]
            for rank in range(4):
                events=(root/"q38_weave"/"vtc22"/f"vtc22-{rank}.jsonl").read_bytes().splitlines()[2:]
                need([json.loads(r)["scheduled"] for r in events]==counts,"mixed steps")
        out[arm]=dict(ref=refs,env=plan["base_env_sha"],seq=seq)
    return out

def compare(a,b,x,y):
    # Q32 native/patch then Q64 native/patch, all matched in request order.
    arms=[a,b,x,y]
    need(len({r["ref"]["owner"] for r in arms})==4 and len({r["env"] for r in arms})==1,"owner or env")
    seen=set()
    stats={}
    split=[]
    for group in zip(*(r["seq"] for r in arms),strict=True):
        u,v,w,z=group
        i=u["i"]
        need(len({(r["i"],r["body"],r["task"]) for r in group})==1 and i not in seen,
             "duplicate or changed case")
        seen.add(i)
        need(all(type(r["correct"]) is bool and type(r["missing"]) is bool and
             not (r["correct"] and r["missing"]) and 1<=len(r["ids"])<=2048 for r in group),"outcomes")
        task=u["task"]
        key="scored" if i in SELECT else "background"
        sub=stats.setdefault(key,{}).setdefault(task,dict(n=0,correct=[0]*4,unparsed=[0]*4,
                      exact32=0,exact64=0,native_equal=0,right_to_wrong32=[],wrong_to_right32=[]))
        sub["n"]+=1
        for j,r in enumerate(group):
            sub["correct"][j]+=int(r["correct"])
            sub["unparsed"][j]+=int(r["missing"])
        p,q,r,s=[t["ids"] for t in group]
        pos=first(p,q)
        sub["exact32"]+=int(pos is None)
        sub["exact64"]+=int(r==s)
        sub["native_equal"]+=int(p==r)
        if u["correct"]!=v["correct"]:
            sub["right_to_wrong32" if u["correct"] else "wrong_to_right32"].append(i)
        if pos is not None:
            split.append(dict(ordinal=i,task=task,scored=i in SELECT,ab=pos,
                              native_cross=first(p,r),patch_vs_other_native=first(q,r),no_hit_pair=first(r,s),
                              patch_vs_no_hit=first(q,s),native_vs_no_hit=first(p,s),
                              alternate_exact=q==r,alternate_through=pos<=min(len(q),len(r),len(p))
                              and q[:pos]==r[:pos]))
    need(len(seen)==32 and set(SELECT)<=seen,"full wave")
    need({k:v["n"] for k,v in stats["background"].items()}==dict(GSM8K=8,HumanEval=4,MMLU=14)
         and {k:v["n"] for k,v in stats["scored"].items()}==dict(GSM8K=2,HumanEval=2,MMLU=2),"task counts")
    return dict(order=["32A","32B","64A","64B"],stats=stats,splits=split,
                refs=[o["ref"] for o in arms],formal=False,lossless=False,causal=False,full_credit=False)

if __name__=="__main__":
    d=Path(sys.argv[1]).resolve(strict=True)
    sides=[]
    for k in (32,64):
        with ProcessPoolExecutor(max_workers=1) as proc:
            obj=proc.submit(read_side,d,k).result(timeout=480)
            sides.extend([obj["A"],obj["B"]])
    print(json.dumps(compare(*sides),sort_keys=True,allow_nan=False))

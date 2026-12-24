"""Audit mixed MMLU responses on yyp. Never score new items for acceptance.

The frozen grade and the pre-existing S159 format diagnostic are independent.
Keep all responses, token IDs, predictions and keys in the local process.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import subprocess as sp
import sys
from unittest.mock import patch

import mmlu159

RULE="a3c40c6cbccaf908d093f63cc44843452e1eed44777c47df534325160de4de79"
PHASES={57:14,136:26,137:0,150:14}


def need(value,msg):
    if not value:
        raise ValueError(msg)


def pin(p,h):
    need(p.resolve(strict=True)==p and sha256(p.read_bytes()).hexdigest()==h,"source drift")


def surface(txt):
    """Literal comparison only. Discard lines with zero or multiple isolated letters."""
    line=txt.strip().splitlines()[-1] if txt.strip() else ""
    choices=re.findall(r"(?<!\w)[ABCD](?!\w)",line)
    return choices[0] if len(choices)==1 else None


def ending(txt):
    """Describe formatting only. Never return an option, match against gold or regrade."""
    lines=[x.strip() for x in txt.splitlines() if x.strip()]
    line=lines[-1] if lines else ""
    return dict(last_parsed=mmlu159.strict_line(txt) is not None,chars=len(line),
                single_uppercase_choice=surface(txt) is not None,
                has_box=r"\boxed" in line,bold="**" in line,nonempty_lines=len(lines))


def divergence(a,b):
    if a==b:
        return None
    return next((i for i,(x,y) in enumerate(zip(a,b),1) if x!=y),min(len(a),len(b))+1)


def labels(rows,rule):
    a,b=([r[arm][rule] for r in rows] for arm in "AB")
    need(all(x is None or x in ("A","B","C","D") for x in a+b),"label")
    yes=[[x==r["gold"] for r,x in zip(rows,col,strict=True)] for col in (a,b)]
    p,q=map(sum,yes)
    return dict(correct=[p,q],missing=[a.count(None),b.count(None)],
                both_parsed=sum(x is not None and y is not None for x,y in zip(a,b)),
                both_missing=sum(x is None and y is None for x,y in zip(a,b)),
                different_labels=[r["ordinal"] for r,x,y in zip(rows,a,b)
                                  if x is not None and y is not None and x!=y],
                different_parseability=[r["ordinal"] for r,x,y in zip(rows,a,b)
                                         if (x is None)!=(y is None)],
                right_to_wrong=[r["ordinal"] for r,x,y in zip(rows,*yes) if x and not y],
                wrong_to_right=[r["ordinal"] for r,x,y in zip(rows,*yes) if y and not x],
                loss_pp=100*(p-q)/len(rows),relative_loss_pct=100*(p-q)/p if p else None)


def summarize(rows,expected):
    need(len(rows)==expected==len({r["ordinal"] for r in rows}) and
         all(r["gold"] in ("A","B","C","D") for r in rows),"cases")
    for r in rows:
        a,b=r["A"],r["B"]
        if a["ids"]==b["ids"]:
            need(a==b,"identical IDs but verdict changed")
    different=[]
    for row in rows:
        a,b=row["A"],row["B"]
        if a["last"]!=b["last"] or a["frozen"]!=b["frozen"]:
            different.append(dict(ordinal=row["ordinal"],first=divergence(a["ids"],b["ids"]),
                                  lengths=[len(a["ids"]),len(b["ids"])],
                                  endings=[a["ending"],b["ending"]]))
    return dict(count=expected,label_changes=different,identical=sum(r["A"]["ids"]==r["B"]["ids"] for r in rows),
                frozen=labels(rows,"frozen"),last_line_diagnostic=labels(rows,"last"))


def read(d,phase):
    pin(Path(mmlu159.__file__),RULE)
    if phase==150:
        x=d/"tw150-q32.EerJ5POh"
        pin(x/"launch.sha256","21080dd8d7c9f09687e35cd14589b36cc4f2eff3dd312e9c3d899161823e383b")
        sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=x,check=True)
        sys.path.insert(0,str(x))
        import smoke150 as dep, launch150
        docs={k:json.loads((x/(k+".json")).read_bytes()) for k in "AB"}
        pin(x/"compare.json","7467b95ab08a17929d18966c9314ebe054fd4814a9f4aec5e8d9a6c8ea23774c")
        need(launch150.pair(docs["A"],docs["B"])==json.loads((x/"compare.json").read_bytes()),"S150")
    elif phase==137:
        z=d/"tw137-graded.GZF9QuS7"
        pin(z/"score137.py","16b944acce0d3bf8a96c4984eb9057fa367ac0d9918abf21e65618a56a639ff6")
        sys.path.insert(0,str(z))
        import score137 as reader
    elif phase==136:
        import score136 as reader
        pin(Path(reader.__file__),"4f3ef19190bdb083ed5bf62a560d660f46ec59bb3e4f082a3d8460b74283d56b")
    import smoke57 as s,score57,score142
    pin(Path(score142.__file__),"c1ab7d7ca74ea4a20c8e79240b08c006d71f36ee0449608fb5a29a5deaabe642")
    pin(Path(score57.__file__),"20ff261b678e30649b496eeb7b8f8b622d50b307173c815f7e18b2ac8934adb5")
    t=dep.setup(d) if phase==150 else s.setup(d) if phase==57 else reader.q.setup(d)
    f=t.f
    m=f.json_file(f.READY)
    gold=f.gold_sources(m)
    post=t.wire.planner.S.S
    need(f.ref(post.__file__)==m["sources"]["postprocess"],"frozen postprocess")
    rows={}
    refs={}
    with (reader.q.wave(t) if phase in (136,137) else nullcontext()):
        for arm in "AB":
            if phase==150:
                owner=d.parent/docs[arm]["owner"]
                t.q.audit.check_list(owner,x/(owner.name+".evidence"),full=True)
                with patch.object(s,"make",dep.make):
                    plan,stats,recs=s.reopen(t,arm,owner)
                need(docs[arm]["plan"]==t.q.digest(owner/s.ROLES[arm]/"ENTRY_PLAN.json"),"entry")
            else:
                fn=score57.checked_owner if phase==57 else reader.checked
                owner,plan,stats,recs=fn(d,t,arm)
            need(len(recs)==stats["peak_client_inflight"]==32,"concurrency")
            root=owner/s.ROLES[arm]
            refs[arm]=dict(owner=owner.name,entry=t.q.digest(root/"ENTRY_PLAN.json"))
            if arm=="B":
                if phase==150:
                    h=dep.check_workers(t,root)
                    need(h==docs[arm]["hits"] and h["direct_calls"]==576,"S150 direct")
                    refs[arm]["direct"]=h["direct_calls"]
                else:
                    h=json.loads(sp.check_output([sys.executable,"-B",score57.__file__,"workers",str(d),str(owner)],
                        input=json.dumps(plan),text=True,timeout=100))
                    need(h["resident"]==692 and h["ranks"]==4,"resident")
                    refs[arm]["direct"]=h["vtc_direct_calls"]
            saved=[]
            for j,((row,body),response) in enumerate(zip(t.batch[0],recs,strict=True)):
                if row["task"]!="MMLU":
                    continue
                i=row["ordinal"]
                s.check_body(row,body)
                ids,txt,why=t.wire.planner.S.completion(response["record"],"MMLU",
                    dict(id=row["id"],prompt_token_ids=body["prompt"]),m["alias"])
                need(ids and why["finish_reason"]=="stop","expected normal EOS")
                digest=sha256(t.wire.C.canonical(ids)).hexdigest()
                if phase==150:
                    need(digest==docs[arm]["digests"][j],"digest")
                g=f.grade(row,txt,gold,post)
                item=dict(ordinal=i,body=t.wire.C.digest(body),gold=g["gold"],smoke=row["score_frozen_smoke"])
                need(g["correct"]==(g["prediction"]==g["gold"]) and item["smoke"]==(i in (1483,1484)),"decision")
                if arm=="A":
                    need(i not in rows,"duplicate")
                    rows[i]=item
                need(i in rows and arm not in rows[i] and all(rows[i][k]==v for k,v in item.items()),"unpaired")
                rows[i][arm]=dict(ids=ids,surface=surface(txt),ending=ending(txt),frozen=g["prediction"],last=mmlu159.strict_line(txt))
                saved.append((ids,txt))
            env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES="",TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                     HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
            out=sp.check_output([plan["argv"][0],"-B",score142.__file__,"decode",str(d)],
                   input=json.dumps([y[0] for y in saved]),text=True,timeout=185,env=env)
            need(json.loads(out.strip().splitlines()[-1])==[y[1] for y in saved],"decoder")
    need(all("B" in row for row in rows.values()),"missing B")
    return refs,rows


def collect(d):
    waves={}
    bodies={}
    responses={}
    for phase,n in PHASES.items():
        with ProcessPoolExecutor(max_workers=1) as proc:
            refs,rows=proc.submit(read,d,phase).result(timeout=480)
        responses[phase]=rows
        bodies[phase]={i:(r["body"],r["gold"]) for i,r in rows.items()}
        group=dict(refs=refs,smoke=summarize([r for r in rows.values() if r["smoke"]],2))
        if n:
            group["background"]=summarize([r for r in rows.values() if not r["smoke"]],n)
        waves[phase]=group
    need(bodies[57]==bodies[150] and set(bodies[57])&set(bodies[136])=={1483,1484},"population")
    for i in (1483,1484):
        need(len({col[i] for col in bodies.values()})==1,"smoke mismatch")
    cross=[]
    for change in waves[57]["background"]["label_changes"]:
        i=change["ordinal"]
        alt=responses[150][i]
        same=responses[57][i]
        letters=[arm[x]["surface"] for arm in (same,alt) for x in "AB"]
        cross.append(dict(ordinal=i,other_profile=150,
                          four_single_letters_identical=None if None in letters else len(set(letters))==1,
                          other_endings=[alt[x]["ending"] for x in "AB"],
                          other_first=divergence(alt["A"]["ids"],alt["B"]["ids"]),
                          native_first=divergence(alt["A"]["ids"],same["A"]["ids"]),
                          candidate_first=divergence(alt["B"]["ids"],same["B"]["ids"])))
    return dict(waves=waves,cross_check=cross,full_credit=False,formal=False,lossless=False,changes_grade=False)


if __name__=="__main__":
    print(json.dumps(collect(Path(sys.argv[1]).resolve(strict=True)),sort_keys=True,allow_nan=False))

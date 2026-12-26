"""Audit how much a frozen first-line pair can tell us, without changing its score.

Only aggregates and catalog ordinals may leave the machine. No fallback grading.
Each invocation reads exactly one sealed pair. An unparsed answer remains unknown.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from format183 import FIRST, KEY, RULE
import mmlu159 as strict
from q64_audit import check, check_list, closed, digest, read
from read170 import manifest

WHEEL = "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"


def describe(txt, row):
    first = next((x.strip() for x in txt.splitlines() if x.strip()), "")
    m = FIRST.match(first)
    last = strict.strict_line(txt) if row["finish"]=="stop" else None
    check(row["missing"] is (m is None) and (row["last"] is None)==(last is None)
          and type(row["correct"]) is bool and (m or not row["correct"])
          and (last is None or type(row["last"]) is bool), "parse")
    if last and m:
        if m[1]==last:
            check(row["correct"]==row["last"], "same answer")
        else:
            check(not (row["correct"] and row["last"]), "two correct labels")
    return dict(first=m[1] if m else None, final=last,
                a_word=bool(re.match(r"^A\s+[a-zA-Z]", first)),
                conflict=bool(m and last and m[1]!=last))


def aggregate(rows):
    counts=Counter()
    for r in rows:
        counts["n"]+=1
        counts["accepted"]+=int(not r["missing"])
        counts["frozen_correct"]+=int(r["correct"])
        counts["a_word"]+=int(r["a_word"])
        counts["a_word_correct"]+=int(r["a_word"] and r["correct"])
        counts["conflict"]+=int(r["conflict"])
        counts["conflict_frozen_correct"]+=int(r["conflict"] and r["correct"])
        counts["conflict_final_correct"]+=int(r["conflict"] and r["last"] is True)
        counts["explicit_final"]+=int(r["last"] is not None)
        counts["final_correct"]+=int(r["last"] is True)
        counts["length"]+=int(r["finish"]=="length")
    return dict(counts)


def compare(left,right):
    check(left and len(left)==len(right) and [a["ordinal"] for a in left]==
          list(range(left[0]["ordinal"],left[0]["ordinal"]+len(left))), "coverage")
    groups=Counter()
    issues={}
    lost=[]
    won=[]
    changed=[]
    for a,b in zip(left,right,strict=True):
        j=a["ordinal"]
        check(j==b["ordinal"] and a["request"]==b["request"], "binding")
        if a["correct"] and not b["correct"]:
            lost.append(j)
        if b["correct"] and not a["correct"]:
            won.append(j)
        if a["ids"]!=b["ids"]:
            changed.append(j)
        else:
            check(a["text"]==b["text"], "same tokens")
        if a["text"]==b["text"] and a["finish"]==b["finish"]:
            check(all(a[k]==b[k] for k in ("first","final","correct","last")), "same answer grade")
            groups["unchanged_response"]+=1
            continue
        if a["missing"] and b["missing"]:
            groups["changed_both_first_missing"]+=1
        if a["final"] is not None and b["final"] is not None:
            if a["final"]==b["final"]:
                check(a["last"]==b["last"], "same final grade")
                groups["changed_same_explicit"]+=1
                continue
            check(not (a["last"] and b["last"]), "different explicit")
            key="explicit_loss" if a["last"] else "explicit_gain" if b["last"] else "both_wrong"
        elif a["last"] is True:
            key="correct_to_length" if b["finish"]=="length" else "correct_to_unparsed"
        elif b["last"] is True:
            key="unparsed_to_correct"
        elif a["finish"]==b["finish"]=="length":
            key="both_length"
        else:
            key="unresolved"
        issues.setdefault(key,[]).append(j)
    check(groups["unchanged_response"]+groups["changed_same_explicit"]+
          sum(map(len,issues.values()))==len(left), "partition")
    return dict(count=len(left),native=aggregate(left),candidate=aggregate(right),
                different_ids=changed,frozen_lost=lost,frozen_won=won,
                groups=dict(groups),diagnostic_ordinals=issues,acceptance=False,lossless=False)


def extract(job,part,k,i,arm,score):
    return _extract(job,part,k,i,arm,score,180 if i>=20 else 170)


def extract_supplement(job,part,k,i,score):
    check(i in (13,14,17) and k in (32,64) and score["wheel"]==WHEEL
          and score["release"]==KEY and job.name=="tw200-fill.Sf0MITCl","supplement")
    return _extract(job,part,k,i,"B",score,200)


def _extract(job,part,k,i,arm,score,stage):
    owner=job.parent/score["owner"]
    check(owner.resolve(strict=True)==owner and owner.parent==job.parent and
          owner.name.startswith(f"tw{stage}-q{k}-{i:03d}{arm.lower()}.")
          and score["index"]==i and score["profile"]==k and score["arm"]==arm
          and score["spec"]["task"]=="MMLU" and score["concurrency"]==32, "owner")
    closed(owner)
    check_list(owner,part/(owner.name+".evidence"),full=True)
    root=owner/("native" if arm=="A" else "candidate")
    check(digest(root/"ENTRY_PLAN.json")==score["entry"], "entry")
    start=score["spec"]["first_ordinal"]
    rows=[]
    for path in sorted(root.glob("batch-*")):
        http=read(path/"HTTP.json")
        check(http["status"]==200 and path.name=="batch-%05d"%(start+len(rows))
              and http["response"]==digest(path/"RESPONSE.json")
              and http["request"]==digest(path/"REQUEST.json"), "wire")
        body=read(path/"REQUEST.json")
        prompts=body.pop("prompt")
        check(body==dict(model="qwen38-27b",max_tokens=2048,ignore_eos=False,temperature=0,
              top_p=1,seed=0,n=1,stream=False,return_token_ids=True), "sampling")
        for idx,(p,c) in enumerate(zip(prompts,read(path/"RESPONSE.json")["choices"],strict=True)):
            s=score["scored"][len(rows)]
            text=c["text"]
            ids=c["token_ids"]
            check(s["ordinal"]==start+len(rows) and c["index"]==idx and c["prompt_token_ids"]==p
                  and s["finish"]==c["finish_reason"] and s["finish"] in ("stop","length")
                  and 0<len(ids)==s["length"]<=2048 and (s["finish"]=="stop" or len(ids)==2048)
                  and sha256(text.encode()).hexdigest()==s["text"]
                  and sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()==s["ids"], "row")
            rows.append(dict(s,request=http["request"],**describe(text,s)))
    check(len(rows)==score["spec"]["count"]==len(score["scored"]) and
          sum(r["correct"] for r in rows)==score["correct"], "totals")
    return rows


def audit(job,k,i,pin):
    check(digest(strict.__file__)==RULE and k in (32,64) and
          i in [13,*range(14,123,3)], "protocol")
    part=job/str(k)/f"part-{i:03d}"
    check(part.resolve(strict=True)==part and digest(part/"results.sha256")==pin,"pin")
    arms=[read(part/f"{a}.score.json") for a in "AB"]
    check(manifest(part,[a["owner"] for a in arms])==pin and arms[0]["spec"]==arms[1]["spec"], "manifest")
    start=1483+128*(i-13)
    for a in arms:
        check(a["spec"]["first_ordinal"]==start and
              a["spec"]["count"]==(128 if i==13 else min(384,1483+14042-start)), "catalog")
    if i>=20:
        check([a["wheel"] for a in arms]==[None,WHEEL] and
              all(a["release"]==KEY for a in arms), "release")
    else:
        check(all("wheel" not in a and "release" not in a for a in arms),"legacy")
    result=compare(*[extract(job,part,k,i,a,s) for a,s in zip("AB",arms,strict=True)])
    old=read(part/"compare.json")
    details=result["diagnostic_ordinals"]
    collect=lambda keys:sorted(j for key in keys for j in details.get(key,[]))
    check(old["different_ids"]==result["different_ids"] and old["frozen"]["lost"]==result["frozen_lost"]
          and old["frozen"]["won"]==result["frozen_won"]
          and old["auxiliary"]["lost"]==collect(["explicit_loss","correct_to_length","correct_to_unparsed"])
          and old["auxiliary"]["won"]==collect(["explicit_gain","unparsed_to_correct"]), "prior decision")
    return dict(result,receipt=pin,profile=k,index=i,version="0.2.0" if i>=20 else "0.1")


if __name__=="__main__":
    job,k,i,pin=sys.argv[1:]
    print(json.dumps(audit(Path(job),int(k),int(i),pin),sort_keys=True,allow_nan=False))

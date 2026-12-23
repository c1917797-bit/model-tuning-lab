"""Offline MMLU scorer controls on yyp. Synthetic inputs to the frozen parser only."""
import sys
import pathlib
sys.path.insert(0,str(pathlib.Path(sys.argv[1])/"tw142-queue.utN3uESI"))
import serial142 as t, queue142 as q, score142
q.checked(q.HERE,"6d0f15b785a5ad8f209ae2ede0b087a5593ec4f3ca7d195583a138c3cc50b1a1")
from collections import Counter
import json
d=pathlib.Path(sys.argv[1])
bundle=t.catalog_for(d)
o,rb,w,f,cat=bundle[1]
post=w.planner.S.S
gsm,mmlu=gold=rb.gold_sources(f)
t.need(o.ref(post.__file__)==f["sources"]["postprocess"],"scorer")
records=score142.read_catalog(q.HERE)
def norm(x): return json.dumps(x,sort_keys=True,allow_nan=False)
suffix=[15666,25,248046,198,248045,74455,198,248068,271,248069,271]
known=set()
subjects=set()
counts=Counter()
largest=0
for i in range(13,123):
    a,data=t.selected(bundle,i)
    spec,items=data[5:7]
    t.need(records[i]["plan"]["spec"]==spec and spec["task"]=="MMLU","shard identity")
    for row,body,identity in items:
        key=row["id"]
        subject,k=key.removeprefix('mmlu-').rsplit('-',1)
        label=mmlu[subject][int(k)]
        t.need(label in ["A","B","C","D"] and key not in known, "key")
        known.add(key)
        subjects.add(subject)
        counts["cases"]+=1
        counts["ends_answer_closed_thinking"]+=body["prompt"][-len(suffix):]==suffix
        counts["six_answer_markers"]+=sum(x==15666 and y==25 for x,y in zip(body["prompt"],body["prompt"][1:]))==6
        largest=max(largest,len(body['prompt']))
        for desc,txt,flag in [("letter",label,True),("answer_prefix","\nAnswer: "+label,True),
                              ("distractor","ABCD"[("ABCD".index(label)+1)%4],False),
                              ("explanation_first","Some explanation.\nAnswer: "+label,False)]:
            answer=rb.grade(row,txt,gold,post)
            t.need(answer["correct"] is flag and answer["gold"]==label,"control")
            counts[desc+"_correct"]+=answer["correct"]
            counts[desc+"_missing"]+=answer["prediction"] is None
t.need(len(known)==14042 and len(subjects)==57 and sum(map(len,mmlu.values()))==14042,"count")
print(norm(dict(synthetic_only=True,subjects=len(subjects),scorer=f["sources"]["postprocess"]["sha256"],
           max_prompt_tokens=largest,counts=dict(counts),lead_pattern=post.MMLU_LEADING.pattern)))

"""Read S57 case-level ID agreement and frozen parser misses without disclosing answers."""
from collections import Counter
import json
from pathlib import Path
import sys
import score57 as audit
from smoke57 import need,setup


def inspect(d):
    t=setup(d)
    f=t.f
    m=f.json_file(f.READY)
    gold=f.gold_sources(m)
    post=t.wire.planner.S.S
    need(f.ref(post.__file__)==m["sources"]["postprocess"],"grading source")
    summaries={}
    groups={}
    for arm in ("A","B"):
        owner,_,_,rows=audit.checked_owner(d,t,arm)
        responses=[]
        missing=0
        correct=0
        stops=Counter()
        for (item,body),row in zip(t.batch[0],rows,strict=True):
            ids,text,eos=t.wire.planner.S.completion(row["record"],item["task"],
                {"id":item["id"],"prompt_token_ids":body["prompt"]},m["alias"])
            responses.append(ids)
            stops[eos["finish_reason"]]+=1
            if item["score_frozen_smoke"] and item["task"]=="MMLU":
                grade=f.grade(item,text,gold,post)
                missing+=grade["prediction"] is None
                correct+=grade["correct"]
        summaries[arm]=dict(owner=owner.name,finish=dict(stops),mmlu_correct=correct,
                            mmlu_no_leading_option=missing)
        groups[arm]=responses
    results=Counter()
    for (item,_),a,b in zip(t.batch[0],groups["A"],groups["B"],strict=True):
        if item["score_frozen_smoke"]:
            results[item["task"]]+=a==b
    return dict(arms=summaries,exact_scored=dict(results),
                exact_wave=sum(a==b for a,b in zip(groups["A"],groups["B"],strict=True)),
                formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]).resolve(strict=True)),sort_keys=True))

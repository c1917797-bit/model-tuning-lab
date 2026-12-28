"""Offline rejection test for one-new-short-prompt per step on the original TP4 layout."""
from collections import Counter
import json
from pathlib import Path
import sys
from tree262 import check, load, signature, trees


def distance(target, length, active, classes):
    # At most 31 concurrent decode requests and two scheduled tokens each.
    # Superset of plausible MTP1 reserves, including zero and all-active steps.
    return sum(signature(row+active,length+active,classes)!=a for row,a in enumerate(target))


def assess(job,history):
    classes=trees(history)
    p,a,_,_=load(job,"A")
    t,b,_,_=load(job,"D")
    check(p==t and set(a[0])==set(range(15435,15525)),"prompts")
    summary=Counter()
    focus={}
    for j in sorted(a[0]):
        lo,hi,n=a[0][j][0]
        check(all(m[j][0]==[lo,hi,n] for m in a),"layout")
        width=hi-lo
        check(0<width<896,"short prompts")
        target=[signature(i,n,classes) for i in range(lo,hi)]
        d=[distance(target,width,z,classes) for z in range(63)]
        shared=all(x[j][1]["0.out.local"][1]==y[j][1]["0.out.local"][1]
                   for x,y in zip(a,b,strict=True))
        moved=any(x[j][1]["0.out.tp"][1]!=y[j][1]["0.out.tp"][1]
                  for x,y in zip(a,b,strict=True))
        summary["prompts"]+=1
        summary["no_exact_layout"]+=min(d)>0
        summary["rows"]+=width
        summary["lower_bound_rows"]+=min(d)
        summary["confirmed_local_same_post_changed"]+=shared and moved
        summary["confirmed_and_no_exact_layout"]+=shared and moved and min(d)>0
        if j in (15468,15478):
            focus[j]=dict(width=width,native=[lo,hi,n],min_different=min(d),max_different=max(d),
                          local_same=shared,post_changed=moved)
    return dict(model_only=True,classes=classes,profile=32,part=122,summary=summary,focus=focus,
                formal=False,lossless=False,observed_candidate=False)


if __name__=="__main__":
    print(json.dumps(assess(*map(Path,sys.argv[1:])),sort_keys=True))

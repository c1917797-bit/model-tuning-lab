"""Check a prior TP4 reduction hypothesis only where all four local inputs match."""
from collections import Counter
import json
from pathlib import Path
import sys
from pair262 import check, digest, load, read

TRAIN="1b7d5c191654b8713620329f449725e0b1207836bd812c60718303573aea82cc"
HOLD="07f4f4f2f9ca2acdd73cde0e73e712456c3560bf0701e45540897688d797e308"


def trees(home):
    a=home/"tw22-tree-audit.json"
    b=home/"tw22-hold-audit.json"
    check((digest(a),digest(b))==(TRAIN,HOLD),"prior tree model")
    check(read(b)["passed"] and read(b)["unique_exact_formula"]=="tp4_k64","calibration")
    zones=read(a)["calibration"]["zones"]
    check(read(a)["passed"] and len(zones)==12 and all(z["zone"]==i and len(z["trees"])==1
          for i,z in enumerate(zones)),"tree classes")
    keys=[z["trees"][0] for z in zones]
    return [keys.index(k) for k in keys]


def signature(row,n,classes):
    # Same K64 intervals as probe23.signature, coalescing equal neighbors (tree_path23).
    span=((1280*n+191)//192)*64
    boundaries=[(i//3)*1280*n+(i%3)*span for i in range(13)]
    result=[]
    for tag,a,b in zip(classes,boundaries,boundaries[1:]):
        if row*5120>=b or (row+1)*5120<=a:
            continue
        if result and result[-1][0]==tag:
            result.pop()
        result.append((tag,min(5120,b-row*5120)))
    check(result and result[-1][1]==5120,"row partition")
    return result


def compare(job,history):
    classes=trees(history)
    p,a,_,_=load(job,"A")
    t,b,_,changed=load(job,"D")
    check(t==p,"prompts")
    for role in ("A","D"):
        d=job.parent/read(job/f"audit{role}.json")["owner"]/"diagnostic"
        for rank in range(4):
            for line in (d/f"observer-{rank}.jsonl").read_bytes().splitlines()[:-1]:
                r=json.loads(line)
                for key in ("0.out.local","0.out.tp"):
                    ev=r["observed"][key]
                    check(ev["width"]==5120 and ev["height"]==sum(r["counts"]),"padded")
    out={}
    for mode,idx in (("complete",1),("last",2)):
        counts=Counter()
        focus={}
        for j in sorted(a[0]):
            same=all(x[j][1]["0.out.local"][idx]==y[j][1]["0.out.local"][idx] for x,y in zip(a,b,strict=True))
            post=all(x[j][1]["0.out.tp"][idx]==y[j][1]["0.out.tp"][idx] for x,y in zip(a,b,strict=True))
            def project(event):
                lo,hi,n=event[0]
                return [signature(i,n,classes) for i in range(lo if idx==1 else hi-1,hi)]
            differences=[i for i,(l,r) in enumerate(zip(project(a[0][j]),project(b[0][j]),strict=True)) if l!=r]
            label="different_local" if not same else ("new_tree" if differences else "same_tree")+("_same" if post else "_changed")
            counts[label]+=1
            if j in (15468,15478):
                focus[j]=dict(label=label,predicted_rows=len(differences),
                              first_predicted_offset=next(iter(differences),None) if idx==1 else None)
        out[mode]=dict(histogram=counts,focus=focus)
    return dict(classes=classes,**out,diagnostic=True,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(compare(*map(Path,sys.argv[1:])),sort_keys=True))

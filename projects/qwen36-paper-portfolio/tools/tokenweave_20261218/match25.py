"""Offline necessary condition for feeding packed AddNorm2 to the same M-row BA.

For a fixed height, H is tri_tree22's K64 communication signature. K is
kprobe25's joint synthetic BA class at that physical row. Within each H,
any rows may exchange slots in this relaxation. The maximum possible number
keeping both labels is the sum of min(native_count,slot_count) over (H,K).
The deficit counts the fewest displaced K labels, not observed BF16 errors.
Zero is inconclusive. The underlying device paths are not inferred here.

python3 -B match25.py --report FILE --report-sha SHA --helpers DIR [--stream DIR]
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
HEIGHTS=(7168,7184,7186,7187,7188,7190,7192,7200,7232,7296,8064)
PINS={
    "tri21_flow":"11fc3729fd2e4e7ee607632e1d7d633fb6fea10634d88a39af5c73cd5264c310",
    "tri_tree22":"49e20db8f3043b6a8672dddc0e346bbcbccad7c4bccf994376e24f4495668aa2",
    "tw_stream":"883b933b7f85e8cef6cc87a3ca3eace4938a0da3954631e5571cb72e93aac60a",
}


def check(condition,message):
    if not condition:
        raise ValueError("match25 "+message)


def identity(data):
    return sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def helpers(root,stream=None):
    """Only execute the exact repository helpers, never code from the report."""
    modules={}
    for name in ("tw_stream","tri21_flow","tri_tree22"):
        base=stream if name=="tw_stream" and stream is not None else root
        path=base/(name+".py")
        check(path.is_file() and not path.is_symlink(),"source path "+name)
        source=path.read_bytes().replace(b"\r\n",b"\n")
        check(sha256(source).hexdigest()==PINS[name],"source drift "+name)
        mod=ModuleType(name)
        mod.__file__=str(path)
        with patch.dict(sys.modules,modules):
            exec(compile(source,str(path),"exec"),vars(mod))
        modules[name]=mod
    tree,tri=modules["tri_tree22"],modules["tri21_flow"]
    check(tree.tri21_flow is tri and tree.tw_stream is modules["tw_stream"],"helper binding")
    scope={"reference":tree.tw_stream}
    exec(compile(tri.LAYOUT,"<original tri21 permutation>","exec"),scope)
    return SimpleNamespace(tree=tree,width=tri.width,permutations=scope["permutations"])


def expand(data):
    keys=set(map(str,HEIGHTS))
    check(set(data["runs"])==set(data["per_height"])==keys and
          data["rows"]==sum(HEIGHTS) and data["cross_rank_control"] is True,
          "synthetic coverage")
    classes=data["classes"]
    check(type(classes) is int and 0<classes<=data["rows"],"joint classes")
    labels={}
    unique=set()
    for m in HEIGHTS:
        rows=[]
        for start,end,c in data["runs"][str(m)]:
            check(all(type(z) is int for z in (start,end,c)) and start==len(rows)<end<=m
                  and 0<=c<classes and (not rows or rows[-1]!=c),"class runs")
            rows.extend([c]*(end-start))
        check(len(rows)==m and len(set(rows))==data["per_height"][str(m)],"class coverage")
        labels[m]=rows
        unique.update(rows)
    check(len(unique)==classes and data["anchors"]=={
        "A":labels[7188][2689],"R_at_A_width":labels[7188][2687],"R":labels[7186][2687]},
        "global classes or anchor drift")
    return labels


def balance(native,slots):
    """Return one signed inventory per (H,K) and the minimum unavoidable loss."""
    a,b=Counter(native),Counter(slots)
    check(Counter(h for h,k in native)==Counter(h for h,k in slots),"incompatible H capacities")
    deficit=sum((a-b).values())
    check(deficit==sum((b-a).values())==len(native)-sum((a&b).values()),"histogram")
    counts=[dict(h=list(h),k=c,native=a[h,c],slots=b[h,c],delta=a[h,c]-b[h,c])
            for h,c in sorted(a.keys()|b.keys())]
    return deficit,counts


def placement(source,n,classes):
    check(7168<=n<=8064 and n%2==0 and len(classes)==n,"unsupported geometry")
    cut=source.width(n)
    order,inv=source.permutations(n,cut)
    check(len(order)==len(inv)==n and [order[i] for i in inv]==list(range(n)),"inverse")
    tree=source.tree
    lost,split=tree.compare(n,order,cut)
    check(lost==0,"current H drift")
    full=tree.boundaries(n)
    original=[(tree.signature(i,full),c) for i,c in enumerate(classes)]
    slots=[]
    for length in (cut,cut,n-2*cut):
        local=tree.boundaries(length)
        start=len(slots)
        slots.extend((tree.signature(j,local),classes[start+j]) for j in range(length))
    check(all(original[i][0]==slots[inv[i]][0] for i in range(n)),"local H mismatch")
    current=sum(original[i]!=slots[inv[i]] for i in range(n))
    minimum,inventory=balance(original,slots)
    check(0<=minimum<=current<=n,"impossible lower bound")
    return dict(n=n,cut=cut,classes=len(set(classes)),crossing_rows=split,
                current_mismatch=current,minimum_mismatch=minimum,
                additional_rows_possibly_preserved=current-minimum,
                inventory=inventory,verdict="class_count_conflict" if minimum else "inconclusive")


def analyze(raw,report_sha,source):
    check(sha256(raw).hexdigest()==report_sha,"report SHA")
    doc=json.loads(raw)
    check(doc["formal"] is False and doc["numerical_gate_passed"] is False
          and doc["hardware_order_identified"] is False and
          all(re.fullmatch(r"[a-f0-9]{64}",doc[k]) for k in ("receipt","pin")),
          "expected diagnostic evidence")
    data=doc["synthetic"]
    check(identity(data)==doc["partition_sha256"],"partition SHA")
    labels=expand(data)
    eligible=[n for n in HEIGHTS if 7168<=n<=8064 and not n%2]
    items=[placement(source,n,labels[n]) for n in eligible]
    return dict(report_sha256=report_sha,owner=doc["owner"],receipt=doc["receipt"],
                pin=doc["pin"],partition_sha256=doc["partition_sha256"],
                sources={**{k+".py":v for k,v in PINS.items()},
                         "match25.py":sha256(Path(__file__).read_bytes()).hexdigest()},
                measured_heights=list(HEIGHTS),excluded=[n for n in HEIGHTS if n not in eligible],
                eligible_heights=eligible,widths=items,rows=sum(eligible),
                current_mismatch=sum(x["current_mismatch"] for x in items),
                minimum_mismatch=sum(x["minimum_mismatch"] for x in items),
                conditional_on_k64=True,device_measurement=False,numerical_gate_passed=False,
                formal=False,hardware_order_identified=False,
                limitations=["K is a finite synthetic class, not an observed reduction tree",
                             "Counts are row placements, not numerical errors or latency",
                             "Reassignment ignores all constraints except H and K",
                             "Only within one schedule. No conclusion across native A/R orders",
                             "Zero mismatch is inconclusive. No actual model outputs used"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report",type=Path,required=True)
    cli.add_argument("--report-sha",required=True)
    cli.add_argument("--helpers",type=Path,default=HERE)
    cli.add_argument("--stream",type=Path)
    opt=cli.parse_args()
    out=analyze(opt.report.read_bytes(),opt.report_sha,helpers(opt.helpers,opt.stream))
    print(json.dumps(out,sort_keys=True,allow_nan=False))

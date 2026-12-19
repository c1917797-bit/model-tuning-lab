"""Compare real prefill row paths against the 12-zone projection hypothesis.

Only aggregate geometry leaves the process. Distinct layouts can have identical
results. A change in the predicted interval does not establish a model error.
"""
from collections import Counter
import json
from pathlib import Path
import sys
import path_drift as paths
from q64_audit import check, digest

PROBED={7184,7200,7722,7218}


def zone(i,n):
    check(0<=i<n, "bad row")
    first=i*12//n
    last=((i+1)*12-1)//n
    return first if first==last else None


def assignments(segments):
    result={}
    for start,count,offset,n,*_ in segments:
        if not (7168<=n<=8064 and n%2==0):
            continue
        for j in range(count):
            z=zone(offset+j,n)
            if z is not None:
                check(start+j not in result, "duplicate position")
                result[start+j]=(z,n)
    return result


def compare(left,right):
    shared=left.keys() & right.keys()
    exact_n={p for p in shared if left[p][1]==right[p][1] and right[p][1] in PROBED}
    changed={p for p in shared if left[p][0]!=right[p][0]}
    return dict(requests=1,comparable=len(shared),changed=len(changed),any_change=int(bool(changed)),
                same_probed_n=len(exact_n),changed_same_probed_n=len(changed&exact_n),
                any_same_probed_n_change=int(bool(changed&exact_n)))


def analyze(a,b,keys,length):
    groups={}
    check(len(keys)==len(set(keys))==32 and a["after"]==b["after"]==sorted(keys),"placement")
    for i,k in enumerate(keys):
        diff=paths.audit.observed.fc.first_diff(a["rows"][i+2]["ids"],b["rows"][i+2]["ids"])
        label="exact"
        if diff is not None:
            e,f=[s["events"][i+2][diff-1] for s in (a,b)]
            check(diff>=max(s["first_placed"][i] for s in (a,b)),"difference before placement")
            label="full" if e.width==f.width==32 else "tail"
        left,right=[assignments(paths.histories(s["layout"],k,length)) for s in (a,b)]
        groups.setdefault(label,Counter()).update(compare(left,right))
    return groups


def main():
    helpers,left,right,receipt=map(Path,sys.argv[1:5])
    pin=sys.argv[5]
    check(digest(receipt)==pin,"receipt changed")
    ctx=paths.audit.entry.setup(helpers,32768,None)
    a=paths.audit.audit(ctx,left,"Aobs")
    b=paths.audit.audit(ctx,right,"Bobs")
    bound=json.loads(receipt.read_bytes())
    original=dict(Aobs=a["summary"],Bobs=b["summary"],comparison=paths.audit.compare(a,b,True))
    check(json.loads(json.dumps(original,allow_nan=False))=={k:bound[k] for k in original},"original receipt")
    keys=[paths.audit.token_hash(x) for x in ctx.prompts[2:]]
    print(json.dumps(dict(receipt_sha256=pin,causal_attribution=False,
                          by_outcome=analyze(a,b,keys,32768)),sort_keys=True))


if __name__=="__main__":
    main()

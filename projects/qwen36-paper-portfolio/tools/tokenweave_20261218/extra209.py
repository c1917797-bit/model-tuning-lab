"""Close supplemented MMLU pairs using the original A and the deployed B."""
import json
from pathlib import Path
import sys
import catalog187
from review200 import supplement,OLD,PIN
from loss208 import sample,first_diff
from q64_audit import check,read,digest


def inspect(job,through):
    check(through in (13,14,17) and digest(job/"launch.sha256")==PIN,"binding")
    orig=job.parent.parent/OLD/catalog187.JOB
    mapping=read(job.parent/"tw195-resume.4gXHL2fW/map.json")
    check(catalog187.packet_digest(mapping)==catalog187.EXPECTED,"map")
    out=[]
    for i in [13,14,17]:
        if i>through:
            break
        pairs=[supplement(job,orig,mapping,k,i) for k in (32,64)]
        for row in pairs:
            k=row["profile"]
            errors=[]
            for j in row["frozen_lost"]:
                a,b,c,d=[sample(src,other,i,arm,j) for other in (k,96-k)
                         for src,arm in ((orig,"A"),(job,"B"))]
                check(len({x[1]["request"] for x in (a,b,c,d)})==1 and a[1]["correct"]
                      and not b[1]["correct"] and a[0]!=b[0],"inputs")
                errors.append(dict(ordinal=j,first_diff=first_diff(a[0],b[0]),
                    other_native_matches_A=a[0]==c[0],other_native_matches_B=b[0]==c[0],
                    other_candidate_matches_B=b[0]==d[0],rows=[t[1] for t in (a,b,c,d)]))
            out.append(dict(profile=k,index=i,receipt=row["receipt"],changed=len(row["different_ids"]),
                       native=row["native"],candidate=row["candidate"],losses=errors))
    return dict(supplements=out,accepted=False)


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]),int(sys.argv[2])),sort_keys=True,allow_nan=False))

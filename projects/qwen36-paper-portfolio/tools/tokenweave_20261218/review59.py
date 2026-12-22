"""Reopen S59 and both controls. No model or device needed.

The two S42 controls use the same release and ingress. S58 used the
original client. Do not mix those populations in a timing comparison.
"""
import json
from pathlib import Path
import sys
import re

PINS={
    "launch.sha256":"4cc59323347e88d80a0a50d8f3f0ddd406b0e7ea2d96ef67d1af25ad3aa3ff86",
    "evidence":"29bc3ca4a7c4aa344dc3c88fd74243b36b329bbae27a79547bf1a5416e355e71",
    "audit.json":"7eb33fe2cfbb27247464be44ec71394a78c181874f9cfa21799fb932e4687e28",
    "start":"d6a97a1c8c8fc97ff0b552a223aaf25659fc157daba087cdcc886ad7287e6179"}
STAGE="tw59-free.kHFeuo02"
OWNER="tw59-b1.RunUgLIh"
FIELDS=("hidden","logits","top","choice","role","prefix","draft")


def require(ok,why):
    if not ok:
        raise ValueError(why)


def profiles(views):
    # Compare values only at the same actual step, slot and scalar position.
    name=("native","C","resident")
    require(len(views)==3 and all(len(v.focus)==512 and v.arm["layout"]==views[0].arm["layout"]
                                 for v in views),"unmatched geometry")
    fields={}
    for key in FIELDS:
        patterns={k:[] for k in ("native_only","C_only","resident_only","all_distinct")}
        for i,rows in enumerate(zip(*(v.focus for v in views),strict=True),1):
            require(all(tuple(r[k] for k in ("step","flat","width"))==
                        tuple(rows[0][k] for k in ("step","flat","width")) for r in rows),
                    "unmatched sampler")
            a,b,c=(r[key] for r in rows)
            if a==b==c:
                continue
            which=("native_only" if b==c else "C_only" if a==c else
                   "resident_only" if a==b else "all_distinct")
            patterns[which].append(i)
        fields[key]=patterns
    return dict(order=name,all_three_equal_positions={k:512-sum(map(len,v.values()))
                for k,v in fields.items()},positions=fields)


def review(d):
    from hashlib import sha256
    n=d/STAGE
    require(n.resolve(strict=True)==n and all((n/k).is_file() and not (n/k).is_symlink()
            and sha256((n/k).read_bytes()).hexdigest()==v for k,v in PINS.items()),
            "stage identity")
    require((n/"relay59/identity").read_text().split()==["2146643","702949706"] and
            all((n/k).read_bytes()==b"2\n" for k in ("audit-exit","relay59/exit")),"S59 status")
    sys.path[:0]=[str(n),str(d/"tw42-free.HZhvNSCt"),str(d/"tw47-proof.a1Rl7FRR"),
                  str(d/"tw19wd"),str(d/"tw22paper")]
    import free59 as v
    f=v.f
    require(v.ROOT==n,"source")
    f.check_list(n,n/"launch.sha256",full=False)
    helpers=d/"pressure02"
    owner=d.parent/OWNER
    ctx=v.setup(helpers)
    require(f.encoded(v.frozen(ctx))==(n/"plan.json").read_bytes(),"changed plan")
    def existing(path,data):
        require(path==n/"evidence" and path.read_bytes()==data,"changed owner")
    doc=f.private(v.audit,once=existing)(helpers,ctx,owner)
    require(f.encoded(doc)==(n/"audit.json").read_bytes() and
            doc["native"]["diagnostic_exit"]==2,"decision drift")
    _,g,q,a,b,p,_,_=v.old.reopen(helpers)
    x=f.private(f.observed,expected=v.expected,c=v.receipt_functions())(ctx,owner,"Bobs")
    pairs={"A_C":f.compare(a,b),"A_resident":f.compare(a,x),"C_resident":f.compare(b,x)}
    require(all(all(y["gates"][k] for k in ("worker_order","events","layout","output","prior_coverage"))
                for y in pairs.values()),"not the aligned triplet")
    points={str(i):[v.old.coordinates(g,u,i) for u in (a,b,x)] for i in (495,506)}
    require(all(left==middle==right for left,middle,right in points.values()),"geometry drift")
    return dict(owners=[w.info["owner"] for w in (a,b,x)],points={k:z[0] for k,z in points.items()},
                pair_tokens={k:r["matched_measured"] for k,r in pairs.items()},
                profiles=profiles((a,b,x)),resident_checks=sum(r["exact_roundtrips"] for r in doc["resident"]),
                diagnostic_exit=2,performance_credit=False,formal=False,numerical_gate_passed=False)


if __name__=="__main__":
    data=json.dumps(review(Path(sys.argv[1]).resolve(strict=True)),sort_keys=True,allow_nan=False)
    require(not re.search("[0-9a-f]{64}",data),"no private fingerprints")
    print(data)

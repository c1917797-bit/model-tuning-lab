"""S116. Check when two S114 native submissions diverge, without sending traffic.

Run from pinned J with PYTHONPATH=W:D/tw19wd:D/tw22paper:F and stdin from this file.
The owner identities and original manifests must be verified by the caller.
No text, model values or individual prompt digests in this report.
"""
from pathlib import Path
import json
import sys
import tree106 as tree
from tree106 import a, f
from first57 import MEASURED, need


def order(left,right):
    need(len(left)==len(right)==len(set(left))==len(MEASURED) and
         set(left)==set(right)==set(MEASURED),"incomplete permutation")
    b={k:i for i,k in enumerate(right)}
    x=[b[k] for k in left]
    return dict(equal=sum(i==j for i,j in enumerate(x)),
                first_difference=next((i+1 for i,j in enumerate(x) if i!=j),None),
                inversions=sum(v>w for i,v in enumerate(x) for w in x[i+1:]))


def wire(side,key):
    times=[x[key] for x in side.trace]
    need(len(times)==32 and all(type(t) is int and t>0 for t in times),"time")
    if len(set(times))!=32:
        return None
    return [x["key"] for x in sorted(side.trace,key=lambda e:e[key])]


def compare(x,y):
    # Report ties instead of imposing an ordering via arrival or file names.
    def ranks(side):
        return dict(first=wire(side,"first_write_ns"),last=wire(side,"last_write_ns"),
                    engine=a.worker(side))
    one,two=ranks(x),ranks(y)
    def contrast(l,r):
        return order(l,r) if l and r else None
    path={k:contrast(one[k],two[k]) for k in one}
    inside=[{k:contrast(v[k],v["engine"]) for k in ("first","last")} for v in (one,two)]
    start=next((i for i,(l,r) in enumerate(zip(x.layout,y.layout),1) if l!=r),None)
    if start is None and len(x.layout)!=len(y.layout):
        start=min(len(x.layout),len(y.layout))+1
    shape=None
    if start is not None and start<=min(len(x.layout),len(y.layout)):
        shape=a.contrast(a.frame(x,start),a.frame(y,start))
    return dict(order_between_runs=path,order_within_run=inside,
                first_different_step=start,first_batch_change=shape,
                order_note="one-based positions, engine order by first presence, not listener receive times")


def group(side,key,trees,classes):
    loc=side.proj[key,0]["loc"]
    return trees.signature(loc,classes)


def compare_trees(x,y,trees,classes):
    table=tree.pair(trees,classes,x,y)
    outcomes={}
    for k in MEASURED:
        u,v=x.proj[k,0],y.proj[k,0]
        if u["inputs"]!=v["inputs"] or u["local_sums"]!=v["local_sums"]:
            kind="upstream_changed"
        else:
            sig=group(x,k,trees,classes)==group(y,k,trees,classes)
            same=u["reduced"]==v["reduced"]
            kind=("same_tree" if sig else "different_tree")+("_same_output" if same else "_different_output")
        prefix=x.first[k]["history"][0]==y.first[k]["history"][0]
        ontime=x.first[k]["worker"]==y.first[k]["worker"]
        entire=f.first_difference(x.rows[k],y.rows[k]) is None
        row=outcomes.setdefault(kind,dict(count=0,same_worker=0,same_first_chunk=0,exact_512=0))
        for name,value in zip(row,(1,ontime,prefix,entire)):
            row[name]+=int(value)
    need(sum(r["exact_512"] for r in outcomes.values())==table["exact_512"],"output count")
    return dict(primary=table,at_zero_groups=outcomes)


def run(job,owners):
    import entry114 as ent
    import tree_path23 as trees
    from hashlib import sha256
    need(sha256(Path(tree.__file__).read_bytes()).hexdigest()=="819d3a3272fc132e17d7c35408848b2644805529eeafb6c377b28c3fbcca75cf"
         and sha256(Path(trees.__file__).read_bytes()).hexdigest()=="fdbee9abd033fa542a1cf2ce620d769488441c86d9854abea1248fb2643f1261",
         "historic reader pins")
    need(ent.HERE==job and len(owners)==2 and len(set(owners))==2,"job")
    need(sha256((job/"launch.sha256").read_bytes()).hexdigest()=="ce7a2f3c6887cb1b9676941da3d034200da6e87f436d411cf79630ca954753f2",
         "S114 manifest")
    ctx,plan=ent.plan(job.parent/f.W)
    need(ent.encoded(plan)==(job/"plan.json").read_bytes(),"launch plan")
    x,y=[ent.reopen(ctx,name,path) for name,path in zip(ent.ROLES,owners)]
    doc=ent.u.report([x,y])
    doc.update(details=[ent.stats(z) for z in (x,y)],
               state=ent.p.state38.compare(x.state,y.state),end_to_end_gate=False)
    need(ent.encoded(doc)==(job/"two.json").read_bytes(),"native pair")
    changes=compare(x,y)
    result=compare_trees(x,y,trees,trees.load_trees(job.parent/"tw22route"))
    need(doc["anchors"]["exact_512"]==result["primary"]["exact_512"]
         and changes["first_different_step"]==doc["first_layout_difference"]
         and changes["order_between_runs"]["engine"]["equal"]==doc["worker_rank_matches"],
         "native reread")
    return dict(diagnostic_only=True,formal=False,throughput_claim=False,timing_authorized=False,
                numerical_gate_passed=False,state=doc["state"],transmission=changes,projection=result)


if __name__=="__main__":
    paths=[Path(v).resolve(strict=True) for v in sys.argv[1:]]
    print(json.dumps(run(paths[0],paths[1:]),sort_keys=True,allow_nan=False,separators=(",",":")))

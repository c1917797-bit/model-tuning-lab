"""Associate first-layer O input mismatches with observed Q64 prefill chunks.

Use the same arguments and original owners as triangle23.py. The replay is
ordered at the API only. Compare every measured sample, including position 0.
The history through a sample ends with its current chunk, including its full q.
Full-history and terminal-chunk comparisons may include future scheduling.
No inference, raw values, performance credit or attribution of token changes.
"""
from collections import Counter
from pathlib import Path

import triangle23 as triangle
from triangle23 import check, digest, p, KEYS, ANCHORS

TRIANGLE="bd53c8ddcbafc8a6637872f28e294ddb494866cfa4fdb6350d8e80d8294260ad"
PAIRS={"AB":(0,1),"BR":(1,2),"AR":(0,2)}
PHYSICAL=("slot","offset","total_rows","frame_width")


def chunks(history):
    """Check all six pre-permutation fields before slicing a request history."""
    h=tuple(tuple(row) for row in history)
    end=0
    for row in h:
        check(len(row)==6 and all(type(n) is int for n in row),"history ABI")
        start,q,slot,offset,total,width=row
        check(start==end and 0<q<=total<=8064 and 0<=slot<width<=32 and
              slot<=offset and (slot==0)==(offset==0) and offset+q+width-slot-1<=total,
              "history geometry")
        end+=q
    check(end==65536,"incomplete prefill")
    return h


def locate(h,pos,loc):
    i=next(i for i,row in enumerate(h) if row[0]+row[1]>pos)
    start,q,slot,offset,total,_=h[i]
    check((start,q,slot,offset+pos-start,total)==tuple(
          loc[field] for field in ("start","q","slot","row","total")),"history vs projection")
    return i


def relation(left,right,a,b,pos):
    """Disjoint stage labels use the earliest observed difference on this row."""
    i,j=locate(left,pos,a["loc"]),locate(right,pos,b["loc"])
    x=tuple(row[:2] for row in left)
    y=tuple(row[:2] for row in right)
    u=tuple(row[2:] for row in left)
    v=tuple(row[2:] for row in right)
    same=dict(previous_chunks=x[:i]==y[:j],current_chunk=x[i]==y[j],
              through_chunks=x[:i+1]==y[:j+1],all_chunks=x==y,last_chunk=x[-1]==y[-1],
              current_physical=u[i]==v[j],through_physical=u[:i+1]==v[:j+1],
              all_physical=u==v,last_physical=u[-1]==v[-1],
              through_history=left[:i+1]==right[:j+1],all_history=left==right)
    for k,name in enumerate(PHYSICAL):
        same["through_"+name]=tuple(row[k] for row in u[:i+1])==tuple(row[k] for row in v[:j+1])
    check(all(len(z[f])==4 for z in (a,b) for f in ("inputs","local_sums")),"rank inventory")
    stage=p.contrast(a,b)["first_observed"]
    tail=sum((i==len(left)-1,j==len(right)-1))
    ranks=[r for r in range(4) if a["inputs"][r]!=b["inputs"][r]]
    return dict(pos=pos,stage=stage,input_diff_ranks=ranks,same=same,
                last_chunk_membership=("neither","one","both")[tail])


def counts(samples):
    """Keep the same-history denominator for each mismatch count."""
    different=[s for s in samples if s["stage"]=="input"]
    return dict(anchors=len(samples),first_observed=Counter(s["stage"] for s in samples),
                input_diff=len(different),
                input_diff_same_through_chunks=sum(s["same"]["through_chunks"] for s in different),
                input_diff_same_all_chunks=sum(s["same"]["all_chunks"] for s in different),
                input_diff_same_through_history=sum(s["same"]["through_history"] for s in different),
                same_through_chunks=sum(s["same"]["through_chunks"] for s in samples),
                same_through_history=sum(s["same"]["through_history"] for s in samples))


def analyze(arms,left,right):
    observations=[]
    first=[]
    requests={}
    diff=p.free.obs.fc.first_diff
    for i,key in enumerate(KEYS[2:],2):
        history=[chunks(arms[k][1]["records"][key]["history"]) for k in (left,right)]
        ids=[arm[0]["rows"][i]["ids"] for arm in arms]
        ab=diff(ids[0],ids[1])
        cohort="exact" if ab is None else "first" if ab==1 else "later"
        samples=[]
        for pos in ANCHORS:
            s=relation(*history,arms[left][2][key,pos],arms[right][2][key,pos],pos)
            s["free_cohort"]=cohort
            samples.append(s)
        observations.extend(samples)
        changed=[s for s in samples if s["stage"]=="input"]
        if changed:
            first.append(changed[0])
        requests[key]=dict(free_cohort=cohort,output_first_diff=diff(ids[left],ids[right]),
                           chunks=[len(h) for h in history],
                           same_all_chunks=samples[-1]["same"]["all_chunks"],
                           same_last_chunk=samples[-1]["same"]["last_chunk"],
                           same_all_physical=samples[-1]["same"]["all_physical"],
                           first_input_difference=changed[0] if changed else None,
                           input_positions=[s["pos"] for s in changed],
                           input_positions_same_through_chunks=[
                               s["pos"] for s in changed if s["same"]["through_chunks"]])

    def groups(field,values):
        return {k:counts([s for s in observations if s[field]==k]) for k in values}

    check(len(observations)==32*12 and len(requests)==32,"measured grid")
    tables={}
    for name in observations[0]["same"]:
        tables[name]={}
        for flag,label in ((True,"same"),(False,"different")):
            bucket=[s for s in observations if s["same"][name]==flag]
            tables[name][label]=dict(anchors=len(bucket),input_diff=sum(s["stage"]=="input" for s in bucket))
    totals=counts(observations)
    conditions={name:(None if not totals["input_diff"] else group["same"]["input_diff"]==0)
                for name,group in tables.items()}
    joint={logical+"_"+physical:counts([s for s in observations
           if s["same"]["through_chunks"]==logical_match and
              s["same"]["through_physical"]==physical_match])
           for logical,logical_match in (("same_chunks",True),("different_chunks",False))
           for physical,physical_match in (("same_physical",True),("different_physical",False))}
    return dict(totals=totals,by_match=tables,by_joint_prefix=joint,
                all_input_differences_have_distinct=conditions,
                by_position=groups("pos",ANCHORS),nonzero=counts([s for s in observations if s["pos"]]),
                by_last_chunk_membership=groups("last_chunk_membership",("both","one","neither")),
                by_free_output=groups("free_cohort",("exact","first","later")),
                first_input_per_request=counts(first),requests_without_input_diff=len(requests)-len(first),
                first_input_by_position=Counter(s["pos"] for s in first),requests=requests)


def summarize(arms,classes,matched):
    # Reuse the complete identity/APC/grid checks. No AR tree predictions
    # are used to classify a difference already present before projection.
    owners,_=triangle.grid(arms)
    return dict(owners=owners,arms=["free_native","free_candidate","ordered_native_replay"],
                pairs={k:analyze(arms,*indices) for k,indices in PAIRS.items()},
                layer=0,anchors_zero_based=list(ANCHORS),token_positions_one_based=True,
                measured_requests=32,warmups_excluded=True,sparse_prefill_only=True,
                physical_history_fields=list(PHYSICAL),through_includes_current_chunk=True,
                all_and_last_may_include_future_chunks=True,tree_model_used=False,
                causal_attribution=False,numerical_gate_passed=False,formal_performance=False)


def audit(opt):
    path=Path(__file__).with_name("triangle23.py").resolve()
    check(Path(triangle.__file__).resolve()==path and digest(path)==TRIANGLE,"triangle source drift")
    # Keep both exact report byte checks and all original source/binding pins.
    examine=p.private(triangle.audit,summarize=summarize,__file__=__file__)
    return dict(examine(opt),triangle_sha256=TRIANGLE)


main=p.private(triangle.main,audit=audit,__doc__=__doc__)


if __name__=="__main__":
    main()

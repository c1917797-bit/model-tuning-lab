"""Private, read-only Q64 prefix cohort. Emit counters and positions only.

Run in tw19wd with python3 -B - "$D" < cohort36.py. Positions in the prompt
are zero-based. The first different generated ID is one-based. The K64 model
is conditional, including on rows with measured first-layer projection height.
No tensor, token, prompt key, response ID, digest or path enters the report.
"""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys

if __name__=="__main__":
    sys.path.insert(0,str(Path(sys.argv[1]).resolve()/"tw19wd"))

import prefix36 as pref
from prefix36 import p,z,c,check,ANCHORS,LENGTH

PREFIX="fd444f65a44158802710de77902d96790cc6fd1d586cfb2d579d767003c67416"
KEYS=tuple(f"request-{i:02}" for i in range(32))
WIDTH=5120


def scalar(n,row):
    return tuple(map(tuple,p.signature(dict(length=n,local=row))))


@lru_cache(maxsize=128)
def native(n):
    """Fill intact intervals in bulk. Evaluate partial boundary rows exactly."""
    check(type(n) is int and 0<n<=8064,"projection height")
    quarter=n*1280
    stride=((quarter+191)//192)*64
    cuts=[(i//3)*quarter+(i%3)*stride for i in range(13)]
    result=[None]*n
    for i,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
        start,stop=(lo+WIDTH-1)//WIDTH,hi//WIDTH
        if start<stop:
            full=((i,0,WIDTH),)
            check(full==scalar(n,start)==scalar(n,stop-1),"interval endpoints")
            result[start:stop]=[full]*(stop-start)
        if lo%WIDTH:
            index=lo//WIDTH
            result[index]=scalar(n,index)
    check(len(result)==n and all(result),"K64 row coverage")
    return tuple(result)


@lru_cache(maxsize=96)
def packed(n):
    """Map all logical rows to their actual split projection positions once per height."""
    inv=pref.inverse(n)
    out=[]
    for i in range(n):
        piece,j,height=inv[i]
        check(piece in (0,1,2) and 0<=j<height,"piece")
        out.append(native(height)[j])
    return tuple(out)


def series(block):
    return packed(block["total"]) if block["split"] else native(block["native_height"])


def forecast(x,y,length=LENGTH):
    """Intersect by absolute prompt position. No rescheduling or replacement of a chunk."""
    def validate(seq):
        end=0
        for b in seq:
            check(b["start"]==end and 0<b["q"]<=b["total"]<=8064 and
                  0<=b["offset"]<=b["total"]-b["q"] and
                  b["geometry_source"] in ("target","other_request","unobserved"),"layout")
            end+=b["q"]
        check(end==length,"coverage")
    validate(x)
    validate(y)
    i=j=begin=0
    first={}
    counts=Counter()
    def mark(name,pos,n):
        if n:
            counts[name]+=n
            first.setdefault(name,pos)
    while begin<length:
        a,b=x[i],y[j]
        ea,eb=a["start"]+a["q"],b["start"]+b["q"]
        end=min(ea,eb)
        n=end-begin
        ia=a["offset"]+begin-a["start"]
        ib=b["offset"]+begin-b["start"]
        uncertain=any(v["geometry_source"]=="unobserved" for v in (a,b))
        if uncertain:
            mark("unknown",begin,n)
        if (a["start"],a["q"])!=(b["start"],b["q"]):
            mark("chunk",begin,n)
            # Counts align to the start of a changed chunk. Its earliest
            # differing actual cut can occur later than that start.
        if ia!=ib:
            mark("row",begin,n)
        if a["total"]!=b["total"]:
            mark("height",begin,n)
        left=series(a)[ia:ia+n]
        right=series(b)[ib:ib+n]
        check(len(left)==len(right)==n,"incomplete intersection")
        def compare(u,v,field):
            if u==v:
                return
            hits=[t for t,(r,s) in enumerate(zip(u,v)) if r!=s]
            mark(field,begin+hits[0],len(hits))
            if field=="signature":
                mark("unknown_changed" if uncertain else "known_changed",begin+hits[0],len(hits))
        compare(left,right,"signature")
        if b["split"]:
            # This full B height is a no-padding counterfactual, not a third arm.
            compare(right,native(b["total"])[ib:ib+n],"split_vs_full")
        if ea!=eb and "cut" not in first:
            first["cut"]=end
        i+=int(ea==end)
        j+=int(eb==end)
        begin=end
    check(counts["signature"]==counts["known_changed"]+counts["unknown_changed"],
          "unscored row")
    return dict(first=first.get("signature"),changed=counts["signature"],
                first_known_geometry=first.get("known_changed"),
                changed_known_geometry=counts["known_changed"],
                missing_geometry=counts["unknown"],first_missing=first.get("unknown"),
                first_row_offset=first.get("row"),first_batch_height=first.get("height"),
                first_chunk_start=first.get("chunk"),first_chunk_cut=first.get("cut"),
                split_vs_unpadded=counts["split_vs_full"])


def sparse(left,right,anchors,first):
    """Calibrate against observed boundaries only where input and local sums agree."""
    counts=Counter()
    first_observed=None
    upstream=ar=None
    hit=None
    for position in anchors:
        a,b=left[position],right[position]
        r=p.contrast(a,b)
        kind=r["first_observed"]
        counts[kind]+=1
        if kind!="equal" and first_observed is None:
            first_observed=[position,kind]
        if kind=="all_reduce" and ar is None:
            ar=position
        if kind in ("input","local_projection") and upstream is None:
            upstream=position
        predicted=r["conditional_k64"][0]!=r["conditional_k64"][1]
        if position==first:
            check(predicted,"forecast inconsistent with observed placement")
            hit=kind
        if r["same_input"] and r["same_local"]:
            counts[("changed" if predicted else "same")+("_equal" if r["same_reduced"] else "_different")]+=1
    check(sum(counts[k] for k in ("input","local_projection","all_reduce","equal"))==len(anchors),
          "anchor count")
    return dict(first_changed=first_observed,first_upstream=upstream,first_matched_input_ar=ar,
                first_forecast_probe=hit if first is not None else "no_forecast",
                counts=dict(counts))


def classify(pred,actual):
    """Exclude only the layer-zero placement explanation, not all reductions."""
    when=pred["first"]
    gap=pred["first_missing"]
    upstream=actual["first_upstream"]
    if upstream is not None and (when is None or upstream<=when) and (gap is None or upstream<=gap):
        return "observed_upstream_before_or_at_first_zone"
    if gap is not None and (when is None or gap<=when):
        return "unknown_geometry_before_first_zone"
    if when is None:
        return "no_layer0_signature_change"
    return {"all_reduce":"first_zone_observed_ar","equal":"first_zone_observed_equal",
            None:"first_zone_unobserved"}[actual["first_forecast_probe"]]


def one(a,b,key,index):
    def blocks(arm,candidate):
        return c.private(pref.geometry,KEY=key)(arm,candidate)
    x,y=[u[1]["records"][key] for u in (a,b)]
    check(x["prompt"]==y["prompt"] and x["request"]==y["request"],"different request")
    left,right=blocks(a,False),blocks(b,True)
    geom=forecast(left,right)
    refs=[{pos:arm[2][key,pos] for pos in ANCHORS} for arm in (a,b)]
    anchors=sparse(*refs,ANCHORS,geom["first"])
    ids=[u[0]["rows"][index]["ids"] for u in (a,b)]
    check(all(len(seq)==512 for seq in ids),"full sequence")
    diff=z.OBS.fc.first_diff(*ids)
    check((x["choice"]==y["choice"])==(diff!=1),"first emission")
    return dict(chunks=[len(left),len(right)],same_chunks=geom["first_chunk_cut"] is None,
                same_history=x["history"]==y["history"],same_hidden=x["hidden"]==y["hidden"],
                same_logits=x["logits"]==y["logits"],first_output_change=diff,
                inferred=geom,observed=anchors,classification=classify(geom,anchors))


def cohort(items):
    groups={}
    probes=Counter()
    exclusions=[]
    for key,row in items.items():
        g,s=row["inferred"],row["observed"]
        probes.update(s["counts"])
        diff=row["first_output_change"]
        ar=s["first_matched_input_ar"]
        upstream=s["first_upstream"]
        if diff is not None and g["missing_geometry"]==0 and g["changed"]==0:
            exclusions.append(key)
        for label in ("all","same_chunks" if row["same_chunks"] else "different_chunks",
                      "same_first_id" if diff!=1 else "different_first_id",
                      "all_ids_equal" if diff is None else "different_ids",
                      "same_first_hidden" if row["same_hidden"] else "different_first_hidden",
                      "same_first_logits" if row["same_logits"] else "different_first_logits"):
            group=groups.setdefault(label,Counter())
            group.update({"requests":1,"same_chunks":int(row["same_chunks"]),
                          "same_history":int(row["same_history"]),"different_ids":int(diff is not None),
                          "with_missing_geometry":int(g["missing_geometry"]>0),
                          "predicted_rows":g["changed"],"missing_geometry_rows":g["missing_geometry"],
                          "observed_matched_input_ar":int(ar is not None),
                          "observed_ar_before_sampled_upstream":int(ar is not None and
                                                                     (upstream is None or ar<upstream)),
                          row["classification"]:1})
    return dict(groups=groups,probe_counts=probes,different_ids_no_predicted_zone_gap=exclusions)


def audit(d):
    check(c.digest(Path(pref.__file__))==PREFIX and tuple(z.OBS.fc.KEYS[2:])==KEYS,
          "prefix reader or request list")
    captured=[]
    def retain(a,b):
        doc=pref.summarize(a,b)
        captured.extend((a,b))
        return doc
    focus=c.private(pref.audit,summarize=retain)(d)
    check(len(captured)==2,"service pair")
    a,b=captured
    items={key:one(a,b,key,i) for i,key in enumerate(KEYS,2)}
    ref=items[pref.KEY]["inferred"]
    prior=focus["inferred_k64"]
    check(ref["changed"]==prior["counts"]["different_signature"]==32 and
          ref["first"]==prior["first"]["different_signature"]==14915,"request-22 control")
    result=cohort(items)
    counts=result["probe_counts"]
    g=result["groups"]
    check((counts["equal"],counts["input"],counts["all_reduce"],counts["local_projection"])==
          (34,317,33,0) and g["same_chunks"]["requests"]==4 and g["all_ids_equal"]["requests"]==6
          and g["same_first_hidden"]["requests"]==g["same_first_logits"]["requests"]==1
          and g["different_first_id"]["requests"]==2,"sealed aggregate controls")
    return dict(result,requests=items,prompt_rows_per_request=LENGTH,layer=0,
                scope="Only 12 first-layer anchors per request observed. "
                      "Unknown frame heights assume no padding. Null first_forecast_probe means unprobed. "
                      "Upstream denotes the observed projection input or local product. "
                      "Prompt offsets zero-based, output positions one-based. "
                      "Earlier causes outside these probes remain possible.",
                formal=False,numerical_approval=False,causal_attribution=False)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve()),sort_keys=True,allow_nan=False))

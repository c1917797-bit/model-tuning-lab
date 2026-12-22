"""Read the sealed Q64 A/B prefill histories for request-22, never run a model.

python3 -B - "$D" < prefix36.py

Only the twelve probe rows have numerical evidence. For an unsampled row we
infer the projection mapping from worker geometry. A step without any observed
projection has no measured physical height. Its estimate assumes no padding.
"""
from functools import lru_cache
import json
from pathlib import Path
import sys

if __name__=="__main__":
    sys.path.insert(0,str(Path(sys.argv[1]).resolve()/"tw19wd"))

import cycle35 as c
from cycle35 import p,z,check

KEY = "request-22"
LENGTH = 65536
ANCHORS = (0,*range(7167,LENGTH,7168),65408,65535)
PINS = {
    "probe23.py":"0e56fd106358106348c2d27ba6daaf2d671ed38dc06d5a339001484b7a32edfd",
    "probe23_fx.py":"9b877ddf5bf7c95c86229f90dfcf95f17b8721a73e5dcf166ea80a58166a6152",
    "recover35.py":"3f361b13274964769438df8815426849413114670bb6813a0b214c8fdd4e0453",
    "tw29-cyclec35-recovered.json":"c33b08ad96fa1e669d68e904556e0855ea57f17af1e2d74ae7e58658bdd4fefa",
    "tw29-cyclec35-recovered-exit":"53c234e5e8472b6ac51c1ae1cab3fe06fad053beb8ebfd8977b010655bfdd3c3",
}


@lru_cache(maxsize=32)
def inverse(n):
    mapping = p.inverse(n)
    check(len(mapping)==n and len(set(mapping.values()))==n,"invalid permutation")
    return mapping


def projection(chunk,row):
    check(0<=row<chunk["total"],"row index")
    if chunk["split"]:
        return inverse(chunk["total"])[row]
    return (0,row,chunk["native_height"])


def geometry(arm,candidate):
    """Use all probes in the same step to check the height, even for an unprobed chunk."""
    service,initial,probes = arm
    focus = initial["records"][KEY]
    check(set(i for k,i in probes if k==KEY)==set(ANCHORS),"target anchors")
    by_step = {}
    for (key,pos),hit in probes.items():
        by_step.setdefault(hit["loc"]["step"],[]).append((key,pos,hit))
    blocks,history = [],[]
    end = 0
    for step,frame in enumerate(service["layout"],1):
        ids = [i for i,row in enumerate(frame) if row[0]==focus["prompt"] and row[1]<LENGTH]
        if not ids:
            continue
        check(len(ids)==1,"duplicate request slot")
        slot = ids[0]
        _,start,q,drafts = frame[slot]
        offset = sum(row[2] for row in frame[:slot])
        _,total,eligible = p.fx._plan23([row[:3] for row in frame])
        check(start==end and not drafts and 0<q<=total<=8064 and start+q<=LENGTH
              and 0<=offset<=total-q,"noncontiguous first-layer prefill")
        end = start+q
        history.append((start,q,slot,offset,total,len(frame)))
        split = candidate and eligible
        siblings = by_step.get(step,[])
        heights = {v["loc"]["length"] for _,_,v in siblings}
        check(split or len(heights)<=1,"inconsistent native projection height")
        height = None if split else next(iter(heights),total)
        check(split or total<=height<=8064,"invalid padded height")
        samples = [pos for pos in ANCHORS if start<=pos<end]
        source = "target" if samples else ("other_request" if siblings else "unobserved")
        block = dict(step=step,start=start,q=q,slot=slot,offset=offset,total=total,
                     width=len(frame),split=split,native_height=height,
                     geometry_source=source,anchors=samples)
        seen = []
        for key,pos,hit in siblings:
            loc = hit["loc"]
            i = loc["slot"]
            check(0<=i<len(frame) and len(hit["inputs"])==len(hit["local_sums"])==4,
                  "probe slot or rank count")
            prompt,begin,size,count = frame[i]
            check(prompt==initial["records"][key]["prompt"] and begin<=pos<begin+size
                  and pos in ANCHORS and not count,"probe request")
            row = sum(r[2] for r in frame[:i])+pos-begin
            piece,local,length = projection(block,row)
            check(loc==dict(step=step,slot=i,row=row,start=begin,q=size,total=total,
                            split=split,length=length,piece=piece,local=local),"probe geometry")
            if key==KEY:
                seen.append(pos)
        check(sorted(seen)==samples,"anchor assigned to wrong step")
        blocks.append(block)
    check(end==LENGTH and history==list(map(tuple,focus["history"])),"prefill history")
    last = blocks[-1]
    check(all(last[k]==focus[k] for k in ("step","slot","offset","start","q","width"))
          and last["total"]==focus["query_rows"],"first emission")
    return blocks


def point(chunk,pos):
    row = chunk["offset"]+pos-chunk["start"]
    piece,local,length = projection(chunk,row)
    return dict(row=row,piece=piece,local=local,length=length)


def compare_blocks(a,b):
    """Intersect the two schedules by absolute position, without rechunking either."""
    def inside(seq,pos):
        return next(v for v in seq if v["start"]<=pos<v["start"]+v["q"])
    cuts = sorted({LENGTH}|{v["start"] for v in a+b})
    ranges = []
    earliest = {}
    totals = {}
    for start,end in zip(cuts,cuts[1:]):
        x,y = inside(a,start),inside(b,start)
        observed = all(k["geometry_source"]!="unobserved" for k in (x,y))
        labels = ("different_signature","different_unsplit","split_vs_unsplit",
                  "different_row","different_total","different_chunk","different_phase64")
        section = dict(start=start,end=end,A_step=x["step"],B_step=y["step"],
                       geometry_observed=observed,first={},counts=dict.fromkeys(labels,0))
        for pos in range(start,end):
            u,v = point(x,pos),point(y,pos)
            left,right = p.signature(u),p.signature(v)
            # Hypothetical full B group. The actual unpartitioned worker
            # height on a split step is unknown, even with probe records.
            flat = p.signature(dict(local=v["row"],length=y["total"])) if y["split"] else right
            flags = (left!=right,left!=flat,right!=flat,
                     u["row"]!=v["row"],x["total"]!=y["total"],
                     (x["start"],x["q"])!=(y["start"],y["q"]),
                     (u["row"]-v["row"])%64!=0)
            for label,flag in zip(labels,flags):
                if flag:
                    section["counts"][label]+=1
                    section["first"].setdefault(label,pos)
                    earliest.setdefault(label,pos)
            if flags[0]:
                if "example" not in section:
                    section["example"] = dict(position=pos,A=u,B=v,A_signature=left,
                                              B_signature=right,anchor=pos in ANCHORS)
                if pos not in ANCHORS:
                    earliest.setdefault("unprobed_signature",pos)
                    if observed:
                        earliest.setdefault("unprobed_signature_known_geometry",pos)
        for label,n in section["counts"].items():
            totals[label] = totals.get(label,0)+n
        ranges.append(section)
    count = sum(x["end"]-x["start"] for x in ranges)
    check(count==LENGTH,"cross-arm coverage")
    return dict(rows=count,first=earliest,counts=totals,intersections=ranges,
                rows_with_observed_step_geometry=sum(x["end"]-x["start"] for x in ranges
                                                     if x["geometry_observed"]),
                different_signature_with_observed_step_geometry=sum(
                    x["counts"]["different_signature"] for x in ranges if x["geometry_observed"]))


def summarize(a,b):
    check(tuple(p.fx.ANCHORS23)==ANCHORS and z.LENGTH==LENGTH,"probe scope")
    x,y = [arm[1]["records"][KEY] for arm in (a,b)]
    check(x["prompt"]==y["prompt"] and x["request"]==y["request"],"different inputs")
    blocks = dict(A=geometry(a,False),B=geometry(b,True))
    matches = []
    for pos in ANCHORS:
        result = p.contrast(a[2][KEY,pos],b[2][KEY,pos])
        check(result["first_observed"]=="equal","historical anchor no longer equal")
        u,v = result["conditional_k64"]
        matches.append(dict(position=pos,equal_signature=u==v))
    return dict(request=KEY,prompt_length=LENGTH,layer=0,
                observed=dict(equal_probe_rows=len(matches),probes=matches,
                              same_first_hidden=x["hidden"]==y["hidden"],
                              same_first_logits=x["logits"]==y["logits"],
                              same_history=x["history"]==y["history"],blocks=blocks),
                inferred_k64=compare_blocks(blocks["A"],blocks["B"]),
                scope="Only probe rows observed numerically. Unobserved steps assume no padding. "
                      "Split vs unsplit B uses the logical height of split steps.",
                causal_attribution=False,numerical_approval=False,formal=False)


def audit(d):
    wd = d/"tw19wd"
    check(c.HERE==wd and all(c.digest(wd/f)==h for f,h in PINS.items()),"source or audit drift")
    import recover35
    check(all(Path(mod.__file__).resolve()==wd/(mod.__name__+".py") for mod in (p,p.fx,recover35)),
          "module location")
    evidence = json.loads((wd/"tw29-cyclec35-recovered.json").read_bytes())
    h = d/"pressure02"
    local,ctx,receipts,ctrl,frozen,owner = recover35.contexts(h)
    check(owner.name==evidence["owner"] and ctrl.name==evidence["control"]==c.CTRL
          and ctrl!=owner and evidence["diagnostic_only"] and not evidence["formal"]
          and not evidence["free_ids_exact"],"historical scope")
    b = c.private(z.inspect,render=c.render,expected=c.expected)(ctx,owner,"Bobs",receipts)
    base,proof = local.setup(h,frozen,c.COVERAGE)
    a = z.inspect(base,ctrl,"Aobs",proof)
    check(ctx.prompts==base.prompts and ctx.env_sha==base.env_sha,"comparison scope")
    original = p.compare(a[0],b[0])
    check(json.loads(json.dumps(original))==evidence["comparison"],"free comparison")
    result = summarize(a[0],b[0])
    case = original["full"]["differences"][KEY]
    seen = result["observed"]
    check(not seen["same_history"] and not seen["same_first_hidden"] and not seen["same_first_logits"]
          and case["first_difference"]==80 and case["first_draft_change"]==81,"historical case")
    seen.update(first_output_change=case["first_difference"],first_draft_change=case["first_draft_change"])
    return result


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve()),sort_keys=True,allow_nan=False))

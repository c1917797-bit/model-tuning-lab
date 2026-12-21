"""One native full-attention boundary. Use dispatch26 CLI with focus26.py.

Only a step-823 diagnostic. Scope is layer 19, rows 22/23, and the logical
prefix of that one request in the same layer. No additional inference.
"""
import json
import dispatch26 as d
from dispatch26 import HERE,t,w,digest,private,check,review

ATTENTION="bea4e410f797557e29cedbb495024147606e74b0e056d725194760ca69296eba"
PINS={"dispatch26.py":"e90b824f6edda31cb2b4d2d4ebe929746c9a3bfc981f11330393f3c37a96cf9d",
      "focus26_probe.py":"8c6b1236567328688eae5b9dbfc67b46b92e8e408362efe6a04229210250d9e3"}
WIDTHS={5120:("norm",),3584:("qkv",),1536:("packed_query","packed_gate","split_q","gate",
        "arg_query","query","attn_out","unified_out","sigmoid_in","sigmoid_out","o_in"),
        256:("packed_key","packed_value","split_k","split_v","arg_key","arg_value","key","value")}
STAGES=tuple(k for names in WIDTHS.values() for k in names)


def render(prompt):
    for k,h in PINS.items():
        check(digest(HERE/k)==h,"probe source drift "+k)
    body=d.render(prompt)+f"\n_ATTENTION26={ATTENTION!r}\n".encode()+w.blob(HERE/"focus26_probe.py")
    compile(body,"<tw_observe.focus26>","exec")
    return body


def setup(helpers,workspace):
    a,control,p=private(d.setup,render=render)(helpers,workspace)
    for ctx in (a,p):
        ctx.binding.update(layer=19,focus_sources=PINS,attention_impl=ATTENTION)
    return a,control,p


expected=private(t.expected,__file__=__file__)


def point(report):
    if not report or not report.get("focus"):
        return dict(complete=False,reason="unobserved"),None
    focus=report["focus"]
    stages=focus["stages"]
    check(focus["name"]=="language_model.model.layers.19.self_attn.attn" and
          (focus["layer"],focus["row"])==(19,22) and set(stages)<=set(STAGES),"focus identity")
    for width,names in WIDTHS.items():
        for k in names:
            if k not in stages:
                continue
            check(len(stages[k])==2 and all(r["width"]==width and review.valid(r["sha"]) and
                  len(r["heads"])==(6 if width==1536 else 0) and all(map(review.valid,r["heads"]))
                  for r in stages[k]),"row digest "+k)
    links={}
    for x,y in (("packed_gate","gate"),("gate","sigmoid_in"),("packed_value","split_v"),
                ("split_q","arg_query"),("split_k","arg_key"),("split_v","arg_value"),
                ("arg_query","query"),("arg_key","key"),("arg_value","value"),
                ("attn_out","unified_out")):
        links[x+"_"+y]=stages[x]==stages[y] if x in stages and y in stages else None
    local=report["projections"]
    if local:
        check(len(local)==1 and (local[0]["layer"],local[0]["kind"],local[0]["height"])==(19,"o",25)
              and all(review.valid(local[0][k]) for k in ("input","local","after")),"O projection")
    links["mul_to_o"]=bool(local and "o_in" in stages and
                           local[0]["input"]==stages["o_in"][0]["sha"])
    cache=focus["metadata"]
    if cache:
        check(cache["length"]==33247 and cache["page"] in (64,128,256,512) and
              cache["pages"]==(33247+cache["page"]-1)//cache["page"] and
              review.valid(cache["block_digest"]),"page bounds")
        for what,source in (("k","key"),("v","value")):
            r=cache[what]
            check(len(r["grid"])==(33247+63)//64 and all(map(review.valid,r["grid"])) and
                  all(review.valid(r[k]) for k in ("prompt","decode","target","draft")),"cache hashes")
            links[what+"_write"]=(source in stages and
                 [r["target"],r["draft"]]==[v["sha"] for v in stages[source]])
    product=focus.get("product_equal")
    complete=bool(not report["errors"] and focus.get("calls")==1 and
                  set(stages)==set(STAGES) and cache and all(links.values()) and product==[True,True])
    return dict(complete=complete,calls=focus.get("calls"),links=links,errors=report["errors"],
                missing=sorted(set(STAGES)-set(stages)),gate_product_exact=product,
                cache_bound=bool(cache)),(stages,cache,local)


def fetch(ctx,owner,arm,rows):
    result,projections=d.extract(ctx,owner,arm,rows)
    if not result["geometry_match"]:
        return result,[]
    points=[]
    for rank in range(4):
        path=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"/f"sample-{rank}.jsonl"
        raw=w.blob(path)
        check(w.sha(raw)==arm["summary"]["trace_sha256"][path.name],"focus receipt")
        report=json.loads(raw.splitlines()[d.STEP])["dispatch26"]
        summary,raw_point=point(report)
        result["ranks"][rank]["focus19"]=summary
        points.append(raw_point)
    result["scope"]="layer 19 only, no full layer coverage"
    result["focus_complete"]=all(x["focus19"]["complete"] for x in result["ranks"])
    return result,points


def difference(left,right):
    x,k,local=left
    y,l,other=right
    out={"target":{},"draft":{},"cache":{}}
    for key in STAGES:
        if key in x and key in y:
            for i,role in enumerate(("target","draft")):
                a,b=x[key][i],y[key][i]
                if a["sha"]!=b["sha"]:
                    out[role][key]=[i for i,(u,v) in enumerate(zip(a["heads"],b["heads"])) if u!=v]
    if k and l:
        for name in ("k","v"):
            a,b=k[name],l[name]
            changes=[i for i,(u,v) in enumerate(zip(a["grid"],b["grid"])) if u!=v]
            sections=[field for field in ("prompt","decode","target","draft") if a[field]!=b[field]]
            out["cache"][name]=dict(changed_sections=sections,changed_64_blocks=len(changes),
                     first_logical_interval=([64*changes[0],min(33247,64*(changes[0]+1))] if changes else None))
        out["same_physical_pages"]=k["block_digest"]==l["block_digest"]
    if local and other:
        out["o_projection_changes"]=[k for k in ("input","local","after") if local[0][k]!=other[0][k]]
    return out


def compare(left,right,scan):
    a,x=left
    b,y=right
    aligned=(scan["comparable_rows"]>=d.OUTPUT and a["device_bound"] and b["device_bound"])
    same=bool(aligned and all(all(m[k]==n[k] for k in ("context","wrapper","padded",
                    "input_shape","position_shape")) for m,n in zip(a["ranks"],b["ranks"])))
    complete=bool(a.get("focus_complete") and b.get("focus_complete"))
    ranks=[difference(i,j) if i and j else None for i,j in zip(x,y)]
    return dict(matched_inputs=aligned,same_dispatch=same,complete=complete,
                original_first_drift_reproduced=bool(aligned and all(
                    scan["prefix"][k]["first"]==d.OUTPUT for k in ("hidden","logits"))),
                rank_differences=ranks,comparable=same and complete,causal_attribution=False,
                cache_scope="Logical [0,33245), appended target 33245, draft 33246 separately",
                head_indices_zero_based=True,partial_differences_are_observations_only=True)


def audit(opt,a,control,p):
    doc=private(d.audit,expected=expected,extract=fetch,compare=compare)(opt,a,control,p)
    doc["focus_bound"]=all(item.get("focus_complete",False) for item in doc["dispatch"].values())
    doc["replay_exact"]=doc["replay_exact"] and doc["focus_bound"]
    return doc


if __name__=="__main__":
    private(t.main,__file__=__file__,setup=setup,expected=expected,audit=audit)()

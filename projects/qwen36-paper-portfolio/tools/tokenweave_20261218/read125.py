"""S125. Cross-reference sealed Q32 rank-0 write receipts. Read-only, no accelerator.

Only a matching whole FP32 SSM digest at identical logical coordinates links
a row-bearing witness to an aggregate-only run. It does not expose a kernel
read, identify a cause or imply another run has the same physical addresses.
"""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


TARGETS = ((805,46,20),(807,5,19),(812,48,17))
STEPS = {s+j for s,_,_ in TARGETS for j in (0,1)}
FIELDS = [(i,k) for i in range(64) for k in (("k","v") if i%4==3 else ("ssm","conv"))]
CELL = 12*128*128*4
Q = 32768
ROW_ARMS = ("A64","B64","A69","B69","R72")
# Owner, inventory under D, inventory SHA, cache41 SHA, optional row64 SHA.
# A60's inventory SHA is in its signed-off diagnostic report.
ARMS = {
    "A60": ("tw60-c1a.XBCWi3SF/Aobs","tw60-state.9idZHFgG/Aobs.evidence",None,
            "defe22d48dee299a3ea549e5c5eefa0ddce05542dbc1db2a7ed5a639b8b202cd",None),
    "B109": ("tw109-path.lFYJ3Whc/Bobs","tw109-chain.rJTTzjiN/evidence",
             "05f81ad42351c5e6f129b44898e4d654d53a598ce2c2e9d839fc0f6c6e19a59f",
             "11e6874d757eeb39d2f3f6d0806d71b5d7f798a68672ab8acaa3ddd9518de4fe",None),
    "B123": ("tw123-live.IKAbmJoa/Bobs","tw123-hhk.uJtPU0YL/evidence",
             "23dfc4204f29403c295280777716292eb15d66e877dcb5d7b267f641190fa96c",
             "2da901c3c195c5f43b9cfd3c4439c4aa29c34c1346ecaaae7ad75cce4a0e676e",None),
    "A64": ("tw64-r1a.2fDZ5e7U/Aobs","tw64-row.m7Tzym6M/Aobs.evidence",
            "33f082d816904046699d0e99a4ecbbcfd2d77c899e201495037dd473488fb804",
            "c89262fdb0fdc6f3ee6cb924879149179c035edca1a78f118f72110152ee45cf",
            "4ff2e800e4be051b73c965132d7b1b158cb2878dedfd0d8ecf1021d31701c410"),
    "B64": ("tw64-r1b.uFtvaxbh/Bobs","tw64-row.m7Tzym6M/Bobs.evidence",
            "e63ddea5f10c6bba599219a5e006c0c28535d8af53e78243911b8e140d317585",
            "2773ce590ffa8a4f66cd17d6f79055403c0dea65b40f5f64b5503fb0e50fb507",
            "602a483d57fff45049e208ca1840ff89950bd990317574bf500f57cfdefb84c0"),
    "A69": ("tw69-f1a.DwFzXn27/Aobs","tw69-fia.vaTsC2S9/Aobs.evidence",
            "68594023933768acd2bd348f0ccbcce3031b69762e5ffd6c0dfdfea8e37b0a20",
            "2304feb0e06b237c3f09c767e5469f621e95f252d002259eb50544edd678b64d",
            "2a5af5210b32a6b7a34fd6aaf1f13328e9666b209ed5a7915dd195df001fb142"),
    "B69": ("tw69-f1b.rzj14RAU/Bobs","tw69-fia.vaTsC2S9/Bobs.evidence",
            "602c7a233e46c503c8100dc0da152e6f7acb3effa2d8b2cbcc0978ba0b2ae1a8",
            "a211e425f8a8d034538bf90726c0de890cc18896a2822f33d3686a379d7fa5d5",
            "056cd7076e063dfb8349e2e99be3df9b748fcc9388ac20545131c5ed66d1d217"),
    "R72": ("tw72-p32.IxvGtXJx/Aobs","tw72-check.KfPX3HKt/R.evidence",
            "86e761cb398f165c98db51afde4e549efdd7520e7eb9d44702753757bf18cdba",
            "1c761fb2bb9ef93c1116b2c791a5f9ebaf1d280889bbd37bc8888443d4784fc8",
            "d57851fb5f4cf5c63326c81d2ced5210399ac6bba6d9c60549685256d2a6e103"),
}
A_REPORT = "e299100eb9737cfea683622d6ec3384fbffb1cd5631581318172413ea445412f"
TRACE = "c9fe78a2bb6066249cbd691c15d293967005fd03f64f6adab52ccb93b23736f0"


def need(ok,msg):
    if not ok:
        raise ValueError("S125 "+msg)


def pin(v):
    return isinstance(v,str) and re.fullmatch("[0-9a-f]{64}",v) is not None


def read(path,digest):
    need(pin(digest) and path==path.resolve(strict=True) and path.is_file(), "file "+path.name)
    raw=path.read_bytes()
    need(sha256(raw).hexdigest()==digest, "file SHA "+path.name)
    return raw


def inventory(raw):
    files={}
    for line in raw.decode().splitlines():
        m=re.fullmatch(r"([0-9a-f]{64})  \./(.+)",line)
        need(m and m[2] not in files and ".." not in m[2].split("/"), "inventory")
        files[m[2]]=m[1]
    return files


def geometry(cache):
    return (cache["layout"],cache["mode"],cache["replay"],cache["page"],
            cache["active_bytes"],cache["channels"],cache["metadata_groups"],
            [(len(ids),d) for ids,d in cache["sequence"]])


def bind_rows(head,cache,doc):
    for k in ("source","length","pid","rank","physical","logical","candidate"):
        need(doc[k]==head[k],"row worker "+k)
    need(doc["schema"]==64 and all(cache[k]==doc[k] for k in
         ("step","layout","mode","replay","states")),"row to whole state")
    ids=cache["metadata_groups"]
    groups=doc["groups"]
    need(len(ids)==64 and set(ids)==set(range(len(groups))) and
         groups[ids[0]]==cache["sequence"] and
         sha256(json.dumps(groups).encode()).hexdigest()==cache["slots"],"cache groups")
    n=sum(len(v) for v,_ in cache["sequence"])
    need(len(doc["rows"])==128,"row channels")
    for idx,(layer,kind) in enumerate(FIELDS):
        if kind!="ssm":
            continue
        seq=groups[ids[layer]]
        slots=[x for line,_ in seq for x in line]
        need([(len(v),d) for v,d in seq]==[(len(v),d) for v,d in cache["sequence"]]
             and len(slots)==len(set(slots))==n and min(slots)>0,"layer slot map")
        rows=doc["rows"][idx]
        need(len(rows)==n and all(pin(v) for v in rows),"SSM row hashes")


def load(d,name):
    owner,listing,seal,whole,parts=ARMS[name]
    root=d.parent/owner
    if name=="A60":
        audit=json.loads(read(d/"tw60-state.9idZHFgG/Aobs.json",A_REPORT))
        need(audit["owner"]==root.parent.name,"A60 owner")
        seal=audit["inventory"]
    files=inventory(read(d/listing,seal))
    def fetch(relative,expected=None):
        key=files[root.name+"/"+relative]
        need(expected is None or expected==key,"sealed file "+name+" "+relative)
        return read(root/relative,key).splitlines()
    cache_lines=fetch("q38_cache41/rank-0.jsonl",whole)
    sample_lines=fetch("q38_observe/sample-0.jsonl")
    head,sample=map(json.loads,(cache_lines[0],sample_lines[0]))
    need(len(cache_lines)==len(sample_lines)==850 and head["schema"]==41
         and head["rank"]==head["logical"]==0 and head["physical"]==2
         and head["length"]==Q and head["candidate"] is name.startswith("B")
         and all(sample[k]==head[k] for k in ("source","length","pid","rank","logical","physical")),
         "rank/worker "+name)
    selected={}
    prefix=sha256()
    for i in range(1,max(STEPS)+1):
        frame=json.loads(sample_lines[i])
        need(frame["step"]==i and frame["rank"]==0 and
             len(frame["rows"])==len(frame["results"]),"sample binding")
        # Exclude ignored partial-prefill emissions. Only the actual decoded
        # prefix is relevant to checking the identity of this comparison.
        emitted=[out for (_,p,q,_),out in zip(frame["rows"],frame["results"]) if p+q>=Q]
        prefix.update(json.dumps([frame["rows"],emitted],separators=(",",":")).encode())
        if i not in STEPS:
            continue
        cache=json.loads(cache_lines[i])
        rows=frame["rows"]
        layout=sha256(json.dumps([r[:3] for r in rows],separators=(",",":")).encode()).hexdigest()
        need(cache["step"]==i and cache["layout"]==layout and
             len(rows)==len(cache["sequence"])==len({r[0] for r in rows}) and
             (cache["mode"],cache["replay"]) in (("FULL",1),("NONE",0)),"frame layout")
        n=0
        for (key,p,q,k),(ids,depth),result in zip(rows,cache["sequence"],frame["results"]):
            emitted,accepted,one,_,draft=result
            need(pin(key) and p>=Q and q==len(ids)==1+k and k in (0,1) and depth in (0,1,2)
                 and emitted==1+int(accepted is True) and
                 ((k==0 and accepted is None and draft is None) or
                  (k==1 and type(accepted) is bool and accepted==(draft==one))),"MTP1 decision")
            n+=q
        need(len(cache["states"])==128 and all((a,b)==key and pin(h) and
             (b!="ssm" or size==n*CELL)
             for key,(a,b,size,h) in zip(FIELDS,cache["states"])),"whole digest or width")
        selected[i]=dict(cache=cache,frame=frame,rows=None,prefix=prefix.hexdigest())
    if parts:
        raw=fetch("q38_row64/rank-0.jsonl",parts)
        need(len(raw)==66,"row file coverage")
        for i in sorted(STEPS):
            doc=json.loads(raw[i-782])
            bind_rows(head,selected[i]["cache"],doc)
            selected[i]["rows"]=doc
    return selected


def label_map(first,ctx):
    rows=ctx["frame"]["rows"]
    labels={}
    need(len(first)==len(rows)==20,"S63 first batch")
    for j,(info,(key,p,q,_)) in enumerate(zip(first,rows)):
        label=info["request"]
        need(re.fullmatch(r"request-(?:[0-2][0-9]|3[01])",label) and
             (info["slot"],info["start"],info["q"],info["depth"])==
             (j,p,q,ctx["cache"]["sequence"][j][1]), "S63 request binding")
        labels[key]=label
    need(len(labels)==len(set(labels.values()))==20,"S63 request inventory")
    return labels


def group(frame,layer):
    return frame["rows"]["groups"][frame["cache"]["metadata_groups"][layer]]


def follow(run,step,layer,j,k):
    here,later=run[step],run[step+1]
    key,p,_,_=here["frame"]["rows"][j]
    emitted,accepted=here["frame"]["results"][j][:2]
    result=dict(accepted=accepted,next_present=False,expected=None,slot_match=None)
    for u,(other,start,q,_) in enumerate(later["frame"]["rows"]):
        if key!=other:
            continue
        need(start-p==emitted,"next cursor")
        slots,depth=group(later,layer)[u]
        prior=group(here,layer)[j][0]
        result.update(next_present=True,expected=k==emitted-1,next_depth=depth,
                      same_base=prior[0]==slots[0],reordered=u!=j)
        if 1<=depth<=q:
            result["slot_match"]=prior[k]==slots[depth-1]
        break
    return result


def compare(runs,names,step,layer,count):
    ref=runs["A60"][step]
    need(ref["cache"]["mode"]=="FULL" and len(ref["frame"]["rows"])==count and
         all(q==2 and k==1 and key in names for key,_,q,k in ref["frame"]["rows"]),
         "target coordinates")
    compared,unmatched=[],[]
    for name,run in runs.items():
        rec=run[step]
        if geometry(rec["cache"])==geometry(ref["cache"]) and rec["frame"]["rows"]==ref["frame"]["rows"]:
            compared.append(name)
        else:
            unmatched.append(name)
    witnesses=[a for a in ROW_ARMS if a in compared]
    def whole(a,l):
        return runs[a][step]["cache"]["states"][2*l][3]
    def parts(a,l):
        return runs[a][step]["rows"]["rows"][2*l]
    groups={}
    for a in compared:
        groups.setdefault(whole(a,layer),[]).append(a)
    links={a:([b for b in witnesses if whole(a,layer)==whole(b,layer)] if a in compared else None)
           for a in ("A60","B109","B123")}
    # Compare every rank-0 SSM channel within the same steps as a negative
    # control. A mismatch at a different layer cannot explain this target.
    diffs=[]
    for l in range(64):
        if l%4==3:
            continue
        classes={}
        for a in witnesses:
            classes.setdefault(whole(a,l),[]).append(a)
        for i,a in enumerate(witnesses):
            for b in witnesses[:i]:
                need((whole(a,l)==whole(b,l))==(parts(a,l)==parts(b,l)),"whole/row disagreement")
        if len(classes)<=1:
            continue
        for row in range(2*count):
            by_row={}
            for a in witnesses:
                by_row.setdefault(parts(a,l)[row],[]).append(a)
            if len(by_row)==1:
                continue
            j,k=divmod(row,2)
            key=ref["frame"]["rows"][j][0]
            diffs.append(dict(layer=l,row=row,target_layer=l==layer,request=names[key],
                         role="draft" if k else "current",row_groups=list(by_row.values()),
                         next_metadata={a:follow(runs[a],step,l,j,k) for a in witnesses}))
    changed={}
    for a in ("B109","B123"):
        if not links["A60"] or not links[a]:
            changed[a]=None
        else:
            changed[a]=[i for i,(x,y) in enumerate(zip(parts(links["A60"][0],layer),
                                                       parts(links[a][0],layer))) if x!=y]
    return dict(step=step,layer=layer,rank=0,mode="FULL",requests=count,active_rows=count*2,
                compatible=compared,excluded_geometry=unmatched,
                event_prefix_matches_A60={a:runs[a][step]["prefix"]==ref["prefix"] for a in compared},
                whole_groups=list(groups.values()),matching_row_sources=links,
                A60_unmatched=not links["A60"],A60_vs_B_changed_row_indices=changed,
                witness_differences=diffs)


def review(d):
    runs={name:load(d,name) for name in ARMS}
    history=json.loads(read(d/"tw63-trace.Hwr3YIqK/report.json",TRACE))["active_writes"]
    need(history["first"]["step"]==805 and history["first"]["layer"]==46,"S63 first")
    names=label_map(history["first_batch"],runs["A60"][805])
    cases=[compare(runs,names,*target) for target in TARGETS]
    return dict(cases=cases,rank=0,physical=2,row_sources=list(ROW_ARMS),
                missing_A60_steps=[x["step"] for x in cases if x["A60_unmatched"]],
                scope="Q32 FULL target FP32 SSM post-write only. Row sources are other executions. "
                      "Next selection is metadata only. Null row indices mean no attribution.",
                controlled_native="R72",causal_attribution=False,kernel_reads_observed=False,
                numerical_gate_passed=False,formal=False,timing_authorized=False)


if __name__=="__main__":
    path,=sys.argv[1:]
    print(json.dumps(review(Path(path).resolve(strict=True)),sort_keys=True,allow_nan=False))

"""Audit mixed and isolated FLA witnesses on the two native fixed24 runs.

Consumes fixed24.py compare output and both exact fixed24.py audit reports.
No state24.setup, inference, mutable model state or device access. A shadow
reuses that arm's *native* incoming state. It is not a full isolated rollout.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace as NS

import compare24 as c
from compare24 import st,check,digest,p,SAME,DIFF,NA

HERE=Path(__file__).resolve().parent
PINS={**c.PINS,
      "compare24.py":"18a8b3b7415d805bdf8e0f70474c8aa7cbbc3d4e4498afbf7013935b877b9e46",
      "fixed24.py":"3a4ee5ed97128740eb25e555327b031aaa9e37b08e86ebf657859b7b243fc402",
      "isolate24_fx.py":"6e9ebbb9b7abc3382f6cd53bd3ed5e57c1a72a641d12301e01b24b28590b67de"}
PAIR=("A","R")
INPUTS=("q","k","v","g","beta")
INITIAL=("initial","kernel_initial")
UNIT=("unit_q","unit_k")
OUTPUT=("fla_out","final")
FIELDS=UNIT+OUTPUT
GATES={"trajectory","http","order","hidden","logits","events","anchors",
       "warm_same_hidden","warm_same_logits"}


def metadata(row,frame):
    """Check actual FLA boundaries against prefill slots and eligible one-row decodes."""
    starts=row["actual_cu"]
    j=row["actual_seq"]
    check(isinstance(starts,list) and len(starts)>1 and starts[0]==0 and
          all(type(v) is int for v in starts) and type(j) is int and
          0<=j<len(starts)-1,"actual cu ABI")
    lens=[b-a for a,b in zip(starts,starts[1:])]
    check(all(0<=s and type(q) is int and q>0 and n in (0,1) and
              (s<65536 and s+q<=65536 and not n and q>2 or s>=65536 and q==n+1)
              for _,s,q,n in frame),"prefill or decode geometry")
    selected=[i for i,n in enumerate(lens) if n>2]
    slots=[i for i,r in enumerate(frame) if r[1]<65536]
    check(all(n>=0 and n!=2 for n in lens) and lens.count(1)<=sum(r[2]==1 for r in frame)
          and [lens[i] for i in selected]==[frame[i][2] for i in slots] and row["slot"] in slots
          and j==selected[slots.index(row["slot"])] and lens[j]==row["q"],"actual cu partition")
    check(starts[j]==row["conv_offset"]==row["fla_offset"] and
          row["conv_slot"]==row["ssm_slot"] and
          row["offset"]==sum(r[2] for r in frame[:row["slot"]]) and
          tuple(frame[row["slot"]][1:3])==(row["start"],row["q"]),"state or packed offset")
    iso=row["isolated"]
    check(set(iso)==set(FIELDS),"isolated inventory")
    for f in FIELDS:
        c.snapshot(iso[f],None if f=="final" else row["q"])
    return dict(cu=starts,seq=j,singletons=lens.count(1),slots=len(frame),slot=row["slot"],
                conv_slot=row["conv_slot"],ssm_slot=row["ssm_slot"],fla_offset=starts[j],
                raw_offset=row["offset"],total=sum(r[2] for r in frame))


def decode(path):
    raw=p.blob(path)
    doc=json.loads(raw)
    check(raw==(json.dumps(doc,sort_keys=True,allow_nan=False)+"\n").encode(),"receipt encoding")
    return doc,st.sha(raw)


def arm(owner,report,comparison,side):
    label=PAIR[side]
    doc,pin=decode(report)
    gates=doc["gates"]
    rec=comparison["receipts"][side]
    prior=doc["prior_order"]
    ext=st.sha(p.blob(HERE/"state24_fx.py")+b"\n"+p.blob(HERE/"isolate24_fx.py"))
    check(rec==dict(owner=owner.name,report_sha256=pin,state_traces=doc["state"]["traces"],
                    gates=gates,reproduced=doc["reproduced"]),"receipt drift "+label)
    check(doc["owner"]==doc["model"]["owner"]==owner.name and doc["roles"]==["Aobs","Aobs"] and
          doc["auditor"]==PINS["native24.py"] and prior["arm"]==label and
          prior["extension"]==ext and prior["source"]==st.SOURCE[label] and
          set(gates)==GATES and all(type(v) is bool for v in gates.values()) and
          doc["reproduced"] is all(gates.values()),"native identity or gate")
    frames,_,pins=p.free.obs.trace(owner/"Aobs"/"q38_observe",65536,prior["observer"])
    layout=[f["rows"] for f in frames]
    check(pins==doc["model"]["trace_sha256"] and
          st.sha(json.dumps(layout,separators=(",",":")).encode())==doc["model"]["layout_sha256"],
          "sampler drift")
    first={}
    for k in st.WANTED:
        path=comparison["requests"][k]["ranks"][0]["paths"][side]
        history=[tuple(s[f] for f in ("start","q","slot","offset","total","width")) for s in path]
        prompt=layout[path[0]["step"]-1][path[0]["slot"]][0]
        first[k]=dict(prompt=prompt,history=history)
    check(len({d["prompt"] for d in first.values()})==len(first),"duplicate prompt")
    raw=dict(layout=layout)
    captures=dict(records=first)
    records,summary=st.read_trace(NS(binding=prior),raw,captures,owner)
    check(summary==doc["state"],"state trace drift")
    geo={k:c.geometry((raw,captures,None),k) for k in st.WANTED}
    meta={}
    for rank,rows in enumerate(records):
        for (k,start),r in rows.items():
            pos=geo[k][start]
            frame=layout[pos["step"]-1]
            info=metadata(r,frame)
            check(meta.setdefault(pos["step"],info["cu"])==info["cu"],"TP packed metadata drift")
            r["_meta"]=info
    return records,geo,first


def compare(x,y,fields):
    out={}
    for k in fields:
        status,reason=c.compare(x[k],y[k])
        result=dict(status=status)
        if reason:
            result["reason"]=reason
        if status==DIFF and "grid" in x[k]:
            cells=[i for i,(l,r) in enumerate(zip(x[k]["grid"],y[k]["grid"])) if l!=r]
            result.update(first_cell=cells[0],different_cells=len(cells))
        out[k]=result
    return out


def all_same(values,names):
    return all(values[k]["status"]==SAME for k in names)


def cross(x,y,where,links):
    native=compare(x["data"],y["data"],INPUTS+INITIAL+FIELDS)
    isolated=compare(x["isolated"],y["isolated"],FIELDS)
    raw_ok=all_same(native,INPUTS)
    initial_ok=all_same(native,INITIAL)
    carry_ok=all(path.get(k,SAME)==SAME for path in links
                 for k in ("initial_to_kernel","written_to_initial","final_to_initial"))
    conv=None if x["start"]==0 else c.compare(x["data"]["conv_in_state"],y["data"]["conv_in_state"])[0]
    unit_ok=all_same(native,UNIT) and all_same(isolated,UNIT) and all(all_same(v,UNIT) for v in where)
    complete=all(v[f]["status"]!=NA for v in (native,isolated,*where) for f in FIELDS)
    eligible=raw_ok and initial_ok and carry_ok and unit_ok and complete
    if not complete or any(v["status"]==NA for v in native.values()):
        label="incomparable"
    elif not initial_ok:
        label="different_incoming_state"
    elif not raw_ok:
        label="different_raw_inputs"
    elif not carry_ok:
        label="unverified_state_transfer"
    elif not unit_ok:
        label="different_normalized_inputs"
    elif not all_same(native,OUTPUT):
        label="native_diff_isolated_equal" if all_same(isolated,OUTPUT) else "both_differ"
    elif not all_same(isolated,OUTPUT):
        label="only_isolated_differs_across_schedules"
    elif any(not all_same(s,OUTPUT) for s in where):
        label="only_within_arm_difference"
    else:
        label="equal"
    return dict(classification=label,eligible=eligible,raw_inputs_equal=raw_ok,
                initial_equal=initial_ok,state_transfer_checked=carry_ok,conv_in_state=conv,
                all_normalized_inputs_equal=unit_ok,native=native,isolated=isolated)


def tally(counter,values):
    for k in FIELDS:
        counter.setdefault(k,Counter())[values[k]["status"]]+=1


def analyze_rank(records,geometry,key,rank,prior,counts):
    paths=c.trace_pair(records,geometry,key,rank)
    check(paths==prior,"native comparison drift")
    by_start=[{p["start"]:p for p in path} for path in paths["paths"]]
    native={r["start"]:r for r in paths["segments"]}
    out=[]
    first=first_matching=None
    for start in sorted(set(by_start[0])|set(by_start[1])):
        segment=dict(start=start,within={},locations={})
        rows=[a[rank].get((key,start)) for a in records]
        where=[]
        for label,row in zip(PAIR,rows):
            if row:
                inside=compare(row["data"],row["isolated"],FIELDS)
                tally(counts[label],inside)
                where.append(inside)
                segment["within"][label]=inside
                segment["locations"][label]=dict(row["_meta"],q=row["q"])
        if start not in native:
            segment.update(eligible=False,classification="unmatched_chunk")
        else:
            old=native[start]
            chains=[x[start]["links"] for x in by_start]
            segment.update(cross(*rows,where,chains),q=old["q"],native_first_cut=old["first_cut"],
                           same_logical_prefix=old["same_logical_prefix"])
            tally(counts["native"],segment["native"])
            tally(counts["isolated"],segment["isolated"])
            if segment["eligible"]:
                tally(counts["eligible_native"],segment["native"])
                tally(counts["eligible_isolated"],segment["isolated"])
            if first is None and old["changed"]:
                first=segment
            if first_matching is None and segment["eligible"] and not all_same(segment["native"],OUTPUT):
                first_matching=segment
        counts["classification"][segment["classification"]]+=1
        out.append(segment)
    return dict(rank=rank,first=first,first_eligible_native_diff=first_matching,segments=out)

def audit(opt):
    check(Path(c.__file__).resolve()==HERE/"compare24.py" and
          all(digest(HERE/k)==v for k,v in PINS.items()),"source drift")
    doc,pin=decode(opt.comparison)
    check(doc["pins"]==PINS and doc["source_file"]==PINS["compare24.py"] and doc["arms"]==list(PAIR)
          and len(doc["receipts"])==2 and doc["layer"]==0 and set(doc["requests"])==set(st.WANTED)
          and opt.control!=opt.replay and opt.report!=opt.replay_report and
          doc["reproduced_both"] is all(r["reproduced"] for r in doc["receipts"]),
          "comparison binding")
    arms=[arm(owner,report,doc,i) for i,(owner,report) in enumerate(
          ((opt.control,opt.report),(opt.replay,opt.replay_report)))]
    counts={k:{} for k in (*PAIR,"native","isolated","eligible_native","eligible_isolated")}
    counts["classification"]=Counter()
    requests={}
    for k in st.WANTED:
        check(arms[0][2][k]["prompt"]==arms[1][2][k]["prompt"],"request identity")
        prior=doc["requests"][k]
        check(len(prior["ranks"])==4,"rank coverage")
        ranks=[analyze_rank([a[0] for a in arms],[a[1][k] for a in arms],k,i,old,counts)
               for i,old in enumerate(prior["ranks"])]
        start=min((r["first"]["start"] for r in ranks if r["first"]),default=None)
        check(start==prior["first_segment_start"],"first native difference")
        first=[dict(rank=r["rank"],**r["first"]) for r in ranks
               if r["first"] and r["first"]["start"]==start]
        requests[k]=dict(first_segment_start=start,first=first,ranks=ranks)
    return dict(pins=PINS,source_file=digest(__file__),comparison_sha256=pin,receipts=doc["receipts"],
                reproduced_both=doc["reproduced_both"],requests=requests,counts=counts,
                scope="native_v_isolated_diagnostic",cell_origin="zero-based inside current chunk",
                cell_size=64,within="each native mixed frame vs its same-arm isolated call",
                isolated="across native schedules, each reusing its own incoming native state",
                eligibility="equal q k v g beta, state, verified carry bytes and all observed unit q/k",
                caveat="Inputs cloned after native execution. The clone has no independent input hash.",
                isolated_rollout=False,formal_performance=False,numerical_gate_passed=False,
                causal_attribution=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("control","replay","report","replay-report","comparison"):
        parser.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve(strict=True))
    out=audit(parser.parse_args())
    print(json.dumps(out,sort_keys=True,allow_nan=False))
    if not out["reproduced_both"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()

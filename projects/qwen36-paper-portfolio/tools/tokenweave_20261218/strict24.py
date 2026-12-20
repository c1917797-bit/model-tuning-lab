"""Read-only independent qualification of retry24.py audit and original TP4 logs.

No device, no setup(), no generated token access. Strict effects refer to one
observed first-layer segment. They cannot establish emitted-token causality.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import cause24 as base
import conv24
import embed24 as emb
import q64_audit
import switch24 as sw
import tail24 as tail
from state24 import digest,check,private,WANTED,p

HERE=Path(__file__).resolve().parent
REFERENCE=("f549a5ffa26d2272a564d2ebe7eb3bf8295bf3779857f93e7ecfcecf6b6f6392",
           "013fab63736257ac4d1ab6ca90b7bbb2bd2d4ec0dfd770d9b558b90edb6347a5")
COMPARISON="0c5bf6e0b672303a487418da2141076964b728d82978cdd956c83542e8bc0c7e"
AR=("A","R")
QKV=("q","k","v")
GATES=("g","beta")
OUT=("fla_out","final")
SWITCH=(*GATES,"initial",*OUT)
CUBE=(*QKV,*SWITCH)
METHODS={"bmm64","pad128"}
SOURCES={"cause24.py","cause24_owner.sh","conv24.py","embed24.py","tw_capture.py",
         "retry24.py","retry24_owner.sh","tail24.py","tail24_owner.sh",*sw.SOURCES}


def valid(h):
    return isinstance(h,str) and re.fullmatch("[0-9a-f]{64}",h) is not None


def hashes(record,fields):
    check(set(record)==set(fields) and all(valid(h) for h in record.values()),"hash inventory")


def weight_hashes(info,rank):
    # Rebuild exactly the BF16 byte ranges used by embed24, without torch.
    result={}
    for name,pieces in emb._rank_runs(rank).items():
        h=sha256()
        for key,start,count in pieces:
            d=info[key]
            with d.path.open("rb") as f:
                f.seek(d.offset+start*emb.HIDDEN*2)
                n=count*emb.HIDDEN*2
                while n:
                    block=f.read(min(n,1024*1024))
                    check(block,"truncated rank weight")
                    h.update(block)
                    n-=len(block)
            check(emb._stat(d.path)==d.identity,"rank shard changed")
        result[name]=h.hexdigest()
    return result


def worker(head,rank,pin,weights):
    check(head["rank"]==rank and head["physical"]==rank+2 and head["pin"]==pin and
          type(head["worker"]) is int and head["worker"]>0,"worker identity")
    model=head["model"]
    check(model["rank"]==rank and model["index"]==emb.INDEX and model["tp"]==4 and
          model["formats"]==dict(norm=2,qkvz=2,ba=2) and
          model["norm"]=="torch.ops._C_ascend.npu_gemma_rms_norm" and model["eps"]==1e-6 and
          model["order"]==["q","k","v","z","b","a"] and
          model["gemm"]=="torch.nn.functional.linear" and model["weight_sha256"]==weights,
          "rank model or weights")
    check(head["native"]["pinned"]==conv24.SOURCES,"native source pins")


def stability(record):
    note=record["stable"]
    native=note["native"]
    check(native=={k:record["ba"][k] for k in ("A","R","solo")} and
          set(note["methods"])==METHODS and note["padded_columns"]==128 and
          note["native_invariant"] is (len(set(native.values()))==1),"native BA control")
    q=record["row"]["q"]
    left=record["row"]["start"]%64
    blocks=(left+q+63)//64
    check(note["grid"]==dict(rows=64,blocks=blocks,left=left,right=blocks*64-left-q),"cell grid")
    result={}
    for method,doc in note["methods"].items():
        values=doc["sha256"]
        hashes(values,native)
        eq={k:values[k]==native[k] for k in native}
        check(set(doc["checks"])==set(native),"BA coverage")
        for k,r in doc["checks"].items():
            check(eq[k]==(r["values"]==0)==(r["rows"]==0)==(r["first"] is None)
                  and r["values"]==r["a_values"]+r["b_values"]
                  and 0<=r["rows"]<=q and r["rows"]<=r["values"]<=24*r["rows"]
                  and all(0<=r[f]<=12*r["rows"] for f in ("a_values","b_values")),"BA counts")
        invariant=len(set(values.values()))==1
        both=eq["A"] and eq["R"]
        result[method]=dict(invariant=invariant,both=both,**eq)
        check(doc["invariant"]==invariant and doc["matches_both"]==both and
              doc["invariant_and_matches_both"]==(both and invariant) and
              all(doc["matches_"+k]==v for k,v in eq.items()),"BA classification")
    return result


def factorial(record,ends,blockers):
    obj=record["tail"]
    cube=obj["cube"]
    check(set(cube)=={i+j+k for i in AR for j in AR for k in AR},"cube inventory")
    projection=obj["projection"]
    check(set(projection)==set(base.interventions(record["row"]["loc"])),"projection inventory")
    for v in projection.values():
        hashes(v,("qkv","z"))
    bad=[]
    for arm in AR:
        if obj["prior_conv"]!=ends[arm]["conv_in_state"]["sha"]:
            bad.append("conv_seed_"+arm)
        if any(projection[arm][f]!=record["project"][arm][f] for f in ("qkv","z")):
            bad.append("projection_"+arm)
    for name,obs in cube.items():
        hashes(obs,CUBE)
        for side,fields in zip(name,(QKV,GATES,("initial",))):
            if any(obs[k]!=ends[side][k]["sha"] for k in fields):
                bad.append(name+"_"+fields[0])
        if name in ("AAA","RRR") and any(obs[k]!=ends[name[0]][k]["sha"] for k in OUT):
            bad.append(name+"_endpoint")
    # All cells with equal computational inputs must agree on both outputs.
    seen={}
    for name,v in cube.items():
        key=tuple(v[f] for f in (*QKV,*GATES,"initial"))
        pair=tuple(v[f] for f in OUT)
        if seen.setdefault(key,pair)!=pair:
            bad.append(name+"_equal_inputs_different_outputs")
    reasons=sorted(set(blockers+bad))
    single={}
    for name,fields in (("RAA",QKV),("ARA",GATES),("AAR",("initial",))):
        changed=any(cube["AAA"][f]!=cube[name][f] for f in fields)
        single[name]=[f for f in OUT if not reasons and changed and
                      cube["AAA"][f]!=cube[name][f]==cube["RRR"][f]]
    return dict(qualified=not reasons,reasons=reasons,single_factor_reproduces_R=single)


def qualify(record,ends,detail,prior,extra=()):
    swt=record["switch"]
    check(set(swt)=={"AA","AR","RR"},"switch inventory")
    for value in swt.values():
        hashes(value,SWITCH)
    aa,ar,rr=(swt[k] for k in ("AA","AR","RR"))
    proj=record["project"]
    blockers=list(extra)
    for arm in AR:
        hashes(proj[arm],(*base.INPUTS,*base.DOWN) if arm=="A" else base.INPUTS)
        for name in base.INPUTS:
            if name not in ends[arm]:
                blockers.append("missing_"+arm+"_"+name)
            elif proj[arm][name]!=ends[arm][name]["sha"]:
                blockers.append("service_"+arm+"_"+name)
    if proj["A"]["norm_in"]!=proj["R"]["norm_in"]:
        blockers.append("unequal_norm")
    if not detail["matched"]:
        blockers.append("original_projection_unmatched")
    if not prior:
        blockers.append("unverified_carry")
    issues=blockers.copy()
    x,y=ends["A"],ends["R"]
    for k in ("qkv","conv_input","z",*QKV,"unit_q","unit_k","initial","kernel_initial"):
        if k not in x or k not in y or x[k]!=y[k]:
            issues.append("unequal_or_absent_"+k)
    if record["row"]["start"] and x["conv_in_state"]!=y["conv_in_state"]:
        issues.append("unequal_conv_history")
    for label,value in (("A",aa),("R",rr)):
        d=ends[label]
        if any(value[k]!=d[k]["sha"] for k in SWITCH):
            issues.append("service_switch_"+label)
        for a,b in (("initial","kernel_initial"),("qkv","conv_input"),("final","written"),
                    ("fla_out","core")):
            if a not in d or b not in d or d[a]!=d[b]:
                issues.append(label+"_"+a+"_transfer")
    if any(proj["A"][k]!=x[k]["sha"] for k in base.DOWN):
        issues.append("A_convolution_or_gate")
    if aa["initial"]!=ar["initial"] or aa["initial"]!=rr["initial"]:
        issues.append("initial_changed")
    if any(ar[k]!=rr[k] for k in GATES):
        issues.append("R_gate_not_fixed")
    ba_changed=any(proj["A"][f]!=proj["R"][f] for f in ("b","a"))
    if not ba_changed or proj["A"]["ba"]==proj["R"]["ba"]:
        issues.append("no_BA_change")
    if not any(aa[k]!=ar[k] for k in GATES):
        issues.append("no_gate_change")
    effects=[k for k in OUT if aa[k]!=ar[k]==rr[k]]
    if not effects or ar!=rr:
        issues.append("R_output_not_reproduced")
    if not detail["sufficient"]:
        issues.append("original_not_sufficient")
    result=dict(strict_sufficient=not issues,projection_qualified=not blockers,
                reasons=sorted(set(issues)),effects=effects if not issues else [],
                stable=stability(record))
    if (record["row"]["key"],record["row"]["start"])==tail.TARGET:
        result["tail"]=factorial(record,ends,blockers)
        check(not result["tail"]["qualified"] or detail["tail"]["qualified"],"tail gate upgrade")
    return result


def carry(last,record,ends):
    if last is None:
        return record["row"]["start"]==0
    prev,old=last
    check(prev["row"]["start"]+prev["row"]["q"]==record["row"]["start"],"carry gap")
    for label,branch in zip(AR,("AA","RR")):
        x,y=old[label],ends[label]
        if not (x["final"]==x["written"]==y["initial"]==y["kernel_initial"] and
                x["conv_out_state"]==y["conv_in_state"] and
                prev["switch"][branch]["final"]==record["switch"][branch]["initial"]==y["initial"]["sha"]):
            return False
    return True


def traces(docs,rank):
    result={}
    for label,doc in zip(AR,docs):
        path=HERE.parent.parent/doc["owner"]/"Aobs"/"state24"/f"rank-{rank}.jsonl"
        raw=p.blob(path)
        check(sha256(raw).hexdigest()==doc["state"]["traces"][path.name],"service trace drift")
        head,*lines=map(json.loads,raw.splitlines())
        check(head==doc["state"]["heads"][rank] and head["rank"]==rank and
              head["physical"]==rank+2 and head["layer"]==0,"observer rank")
        rows=[r for line in lines for r in line["rows"]]
        result[label]={(r["key"],r["start"]):r for r in rows}
        check(len(rows)==len(result[label])==doc["state"]["segments_per_rank"],"service inventory")
    return result


def read_original(opt,cfg):
    paths=(opt.report,opt.replay_report)
    check(tuple(digest(path) for path in paths)==REFERENCE and digest(opt.comparison)==COMPARISON,
          "fixed24 reports changed")
    docs=[json.loads(p.blob(path)) for path in paths]
    cmp=json.loads(p.blob(opt.comparison))
    check(cmp["arms"]==list(AR) and all(cmp["receipts"][i]["report_sha256"]==REFERENCE[i]
          and cmp["receipts"][i]["owner"]==d["owner"] for i,d in enumerate(docs)),"A/R binding")
    check(all(cfg["sources"].get(k)==v for k,v in cmp["pins"].items()) and
          SOURCES<=set(cfg["sources"]) and cfg["frozen"]==base.FROZEN and
          cfg["weights"]==conv24.manifest() and cfg["tail"]==list(tail.TARGET) and
          cfg["other_rows"]=="zero" and cfg["formal"] is False,"plan scope")
    again=private(sw.audit,explain=tail.evaluate)(opt.plan,opt.pin,opt.out,paths)
    check(p.blob(opt.audit)==(json.dumps(again,sort_keys=True,allow_nan=False)+"\n").encode(),
          "retry audit drift")
    check(again["original_replays"]==cmp["reproduced_both"]==all(
        all(d["gates"].values()) for d in docs),"original replay gates")
    return docs,cmp,again


def audit(opt):
    cfg=base.load_plan(opt.plan,opt.pin)
    q64_audit.closed(opt.out.parent)
    listing=opt.out.parent/"SHA256SUMS"
    files={(opt.out.parent/line[66:]).resolve() for line in listing.read_text().splitlines()}
    check(opt.out.name=="results" and set(opt.out.iterdir())==
          {opt.out/f"rank-{i}.jsonl" for i in range(4)} and set(opt.out.iterdir())<=files,
          "MAIN rank evidence")
    docs,cmp,original=read_original(opt,cfg)
    info=emb._ranges(emb.MODEL)
    summary=Counter()
    first={}
    observations=[]
    workers=set()
    bindings=[]
    expected={(r["key"],r["start"]) for r in cfg["rows"]}
    check({key for key,_ in expected}==set(WANTED) and len(expected)==len(cfg["rows"]) and
          len(original["rows"])==4*len(expected) and tail.TARGET in expected,"segment inventory")
    for rank in range(4):
        path=opt.out/f"rank-{rank}.jsonl"
        raw=p.blob(path)
        check(sha256(raw).hexdigest()==original["worker_sha256"][path.name],"worker drift")
        head,*rows=map(json.loads,raw.splitlines())
        worker(head,rank,opt.pin,weight_hashes(info,rank))
        workers.add(head["worker"])
        bindings.append(head["native"])
        check(bindings[-1]==bindings[0] and [r["row"] for r in rows]==cfg["rows"],"worker coverage")
        logs=traces(docs,rank)
        check(all(set(v)==expected for v in logs.values()),"trace segment coverage")
        history={}
        for i,event in enumerate(rows):
            old=original["rows"][rank*len(rows)+i]
            r=event["row"]
            key,start=r["key"],r["start"]
            check(r["index"]==base.comp.st.prev.KEYS.index(key) and
                  (old["rank"],old["key"],old["start"])==(rank,key,start),"original record")
            prior=cmp["requests"][key]["ranks"][rank]
            inputs={}
            extra=[]
            if not original["original_replays"]:
                extra.append("original_replay_not_reproduced")
            if not valid(head["native"].get("causal_sha256")):
                extra.append("missing_causal_binary_digest")
            for j,label in enumerate(AR):
                row=logs[label][key,start]
                loc=next(x for x in prior["paths"][j] if x["start"]==start)
                check(all(row[k]==loc[k] for k in ("q","slot","offset","conv_slot","ssm_slot",
                      "conv_offset","fla_offset")) and row["q"]==r["q"] and
                      r["loc"][j]==[loc["offset"],loc["total"]],"layout mismatch")
                inputs[label]=row["data"]
            ok=carry(history.get(key),event,inputs)
            history[key]=event,inputs
            row=qualify(event,inputs,old,ok,extra)
            earliest=prior["first_difference"]
            first_ba=bool(earliest and earliest["start"]==start and
                          set(earliest["first_cut"])<=set(("ba","a","b")) and earliest["first_cut"])
            row.update(rank=rank,key=key,start=start,first_observed_BA=first_ba,prior_carry_ok=ok)
            observations.append(row)
            summary["segments"]+=1
            for name in ("strict_sufficient","projection_qualified","first_observed_BA"):
                summary[name]+=int(row[name])
            if row["strict_sufficient"]:
                first.setdefault(key,{}).setdefault(rank,start)
                summary["strict_at_first_observed_BA"]+=int(first_ba)
            if "tail" in row:
                summary["qualified_tail"]+=int(row["tail"]["qualified"])
            if row["projection_qualified"]:
                for name,method in row["stable"].items():
                    for field,value in method.items():
                        summary[name+"_"+field]+=int(value)
                    summary[name+"_invariant_and_both"]+=int(method["invariant"] and method["both"])
    check(len(workers)==4,"worker reuse")
    return dict(counts=summary,first_strict=first,rows=observations,
                reproduced_both=original["original_replays"],plan_pin=opt.pin,
                reports=REFERENCE,comparison=COMPARISON,original_audit=digest(opt.audit),
                owner=opt.out.parent.name,manifest=digest(listing),worker_sha256=original["worker_sha256"],
                native=bindings[0],source_file=digest(__file__),
                scope="first_strict is the earliest qualified segment per rank, not a token cause",
                limitations=["GEMM and convolution outputs checked against service digests",
                             "No independent pin for the causal convolution binary",
                             "No per-invocation post-L2 or embedding digest in retry24"],
                numerical_gate_passed=False,formal_performance=False,token_causation=False)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","out","report","replay-report","audit"):
        cli.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve(strict=True))
    cli.add_argument("--pin",required=True)
    cli.add_argument("--comparison",type=Path,default=HERE/"tw24-compare.json")
    out=audit(cli.parse_args())
    print(json.dumps(out,sort_keys=True,allow_nan=False))
    if not out["reproduced_both"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()

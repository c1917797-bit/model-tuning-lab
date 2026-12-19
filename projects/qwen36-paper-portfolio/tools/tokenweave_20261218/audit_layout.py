"""Audit one physical placement and compare two freely admitted measured groups."""
import argparse
from collections import Counter
import json
from pathlib import Path

import audit_observe as observed
import layout_entry as entry
from q64_audit import check, digest, read
from tw_layout import FILES
from tw_observe import digest as token_hash

# Identical transport, TP4 and sample validation with the new exact stage plan.
read_arm = entry.private(observed.arm,entry=entry)


def swap_count(before,after):
    current = list(before)
    count = 0
    for i,k in enumerate(after):
        j = current.index(k)
        if i!=j:
            current[i],current[j] = current[j],current[i]
            count += 1
    return count


def validate(record,frame,cases,length):
    before,after = record["before"],record["after"]
    keys = list(cases)[2:]
    check(len(set(keys))==len(keys)==32 and sorted(before)==after==sorted(keys) and
          record["swaps"]==swap_count(before,after)>0 and record["groups"]>0
          and record["state_equal"] is True and record["plan_equal"] is True,
          "membership, state, swaps or sort failure")
    check([x[0] for x in frame["rows"]]==after and
          len(frame["results"])==len(record["states"])==32,"actual sample order")
    by_key = {}
    for row,result,state in zip(frame["rows"],frame["results"],record["states"]):
        key,start,q,drafts = row
        pos,count,previous,draft = state
        check(start==pos and length<=pos<length+511 and q==2 and drafts==1 and
              count in (1,2) and token_hash([cases[key]["ids"][pos-length]])==previous and
              draft==result[4] and type(result[1]) is bool,"prior token or next draft mismatch")
        by_key[key] = pos-length+2
    return by_key


def audit(ctx,owner,role):
    result = read_arm(ctx,owner,role)
    root = owner.resolve(strict=True)/role
    plan = read(root/"ENTRY_PLAN.json")
    frames,pids,pins = observed.trace(root/"q38_observe",ctx.length,
                                     plan["plugin_hashes"]["tw_observe.py"])
    check(pins==result["summary"]["trace_sha256"],"sample evidence drift")
    cases = dict(zip(map(token_hash,ctx.prompts),result["rows"]))
    full = [(i,f) for i,f in enumerate(frames,1) if len(f["rows"])==32 and
            all(r[1]>=ctx.length and r[2:]==[2,1] for r in f["rows"])]
    check(full,"no full MTP1 step")
    step,first = full[0]
    folder = root/"q38_layout"
    check({f.name for f in folder.iterdir()}=={f"layout-{i}.json" for i in range(4)},
          "missing or extra placement files")
    reference = None
    manifests = {}
    for rank,pid in enumerate(pids):
        path = folder/f"layout-{rank}.json"
        manifests[path.name] = digest(path)
        event = read(path)
        check(event["rank"]==event["logical"]==rank and event["physical"]==rank+2 and
              event["pid"]==pid and event["pins"]==FILES and event["length"]==ctx.length
              and event["source"]==plan["plugin_hashes"]["tw_layout.py"],"rank or source drift")
        current = {k:v for k,v in event.items() if k not in ("rank","logical","physical","pid")}
        if reference is None:
            reference = current
        check(current==reference,"rank layout disagreement")
    starts = validate(reference,first,cases,ctx.length)
    expected = reference["after"]
    full_decode = [(i,f) for i,f in enumerate(frames,1) if i>=step and len(f["rows"])==32
                   and all(row[1]>=ctx.length for row in f["rows"])]
    check(all([r[0] for r in f["rows"]]==expected for _,f in full_decode),"full slots drifted")
    result["first_placed"] = [starts[k] for k in list(cases)[2:]]
    result["before"] = reference["before"]
    result["after"] = expected
    result["summary"]["placement"] = dict(sha256=manifests,first_sampler_step=step,
                  swaps=reference["swaps"],groups=reference["groups"],full_mtp1_steps=len(full),
                  full_decode_steps_checked=len(full_decode),placement_events_per_rank=1,
                  minimum_first_token=min(starts.values()),maximum_first_token=max(starts.values()))
    return result


def compare(a,b,detail):
    check(a["after"]==b["after"],"different admitted members or execution layout")
    result = observed.comparison(a,b,detail)
    bins = Counter()
    for i,(l,r) in enumerate(zip(a["first_placed"],b["first_placed"]),2):
        token = observed.fc.first_diff(a["rows"][i]["ids"],b["rows"][i]["ids"])
        if token is None:
            bins["equal"] += 1
            continue
        x,y = a["events"][i][token-1],b["events"][i][token-1]
        phase = ("before_both" if token<min(l,r) else "before_one" if token<max(l,r)
                 else "both_full" if x.width==y.width==32 else "after_shrink")
        bins[phase+("_same_slot" if x.slot==y.slot else "_different_slot")] += 1
    result.update(same_members_after=True,same_first_full_order=True,
                  changed_slots_before=sum(i!=j for i,j in zip(a["before"],b["before"])),
                  first_difference_vs_placement=bins)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    entry.options(parser)
    parser.add_argument("--aobs",required=True,type=Path)
    parser.add_argument("--bobs",type=Path)
    parser.add_argument("--detail",action="store_true")
    args = parser.parse_args()
    ctx = entry.setup(args.helpers,args.length,args.frozen)
    a = audit(ctx,args.aobs,"Aobs")
    result = dict(length=args.length,output=512,bs=32,Aobs=a["summary"],slot_base=0,token_base=1,
                  formal_performance=False,causal_attribution=False,same_schedule_certified=False,
                  numerical_gate_passed=False)
    if args.bobs:
        b = audit(ctx,args.bobs,"Bobs")
        result["Bobs"] = b["summary"]
        result["comparison"] = compare(a,b,args.detail)
    print(json.dumps(result,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()

"""Audit actual API-to-core admission, HTTP, sampler slots and MTP1 outcomes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import audit_observe as observed
import wave_entry as entry
import tw_wave as wave
from q64_audit import check, digest, read

read_arm = entry.private(observed.arm,entry=entry)


def stream(folder,role,pin):
    path, = folder.glob(f"{role}-*.jsonl")
    header,*events = [json.loads(line) for line in path.read_bytes().splitlines()]
    names = wave.API if role=="api" else wave.CORE
    check(header["role"]==role and type(header["pid"]) is int and header["pid"]>0
          and path.name==f"{role}-{header['pid']}.jsonl" and header["source"]==pin
          and header["pins"]=={k:wave.FILES[k] for k in names} and header["wait_ms"]==wave.WAIT_MS,
          "source or process identity")
    return header["pid"],events,digest(path)


def validate(api,core,cases,length):
    """Use actual native enqueue order. Never infer it from HTTP completion."""
    check(len(api)==len(core)==len(cases)==34 and len({x["rid"] for x in api})==34 and
          {x["key"] for x in api}==set(cases),"missing or duplicate member")
    sent = sorted(api,key=lambda x:x["dispatch"])
    check(all(x["dispatch"]<y["dispatch"] for x,y in zip(sent,sent[1:]))
          and all(x["queued"]<y["queued"] for x,y in zip(core,core[1:])),"ambiguous dispatch order")
    for x,y in zip(sent,core):
        row = cases[x["key"]]
        check(x["rid"]==y["rid"] and x["priority"]==y["priority"]==0 and y["tokens"]==length
              and row["submit"]<=x["visible"]<=x["ready"]<=x["dispatch"]<=x["sent"]<=row["end"]
              and x["dispatch"]<=y["queued"]<=row["first"],"native queue, priority or clock mismatch")
    check([x["key"] for x in sent[:2]]==list(cases)[:2] and
          sent[0]["size"]==sent[1]["size"]==1,"warmup membership")
    waves,arrivals,dispatched = [],[],[]
    latency,spread,overruns = [],[],[]
    count = 0
    while count<len(sent):
        x = sent[count]
        n,cap = x["size"],x["capacity"]
        check(1<=n<=cap and count+n<=len(sent),"invalid wave size")
        group = sent[count:count+n]
        visible = sorted(group,key=lambda e:e["arrival"])
        reason = "capacity" if n==cap else "deadline"
        check([t["order"] for t in group]==list(range(n)) and
              [t["arrival"] for t in visible]==list(range(n)) and
              all(u["visible"]<=v["visible"] for u,v in zip(visible,visible[1:]))
              and all(t["wave"]==len(waves)+1 and t["size"]==n and t["capacity"]==cap
                      and t["ready"]==x["ready"] and t["reason"]==reason for t in group)
              and group==sorted(visible,key=lambda e:e["key"]),"window, member or stable sort drift")
        elapsed = (x["ready"]-visible[0]["visible"])/1e6
        if reason=="deadline":
            check(elapsed>=wave.WAIT_MS-2,"released before timer")
        waves.append(n)
        if count>=2:
            latency.append(elapsed)
            spread.append((visible[-1]["visible"]-visible[0]["visible"])/1e6)
            overruns.append(max(0,elapsed-wave.WAIT_MS))
            arrivals.extend(t["key"] for t in visible)
            dispatched.extend(t["key"] for t in group)
        count += n
    check(len(dispatched)==32 and waves[:2]==[1,1],"measured cohort")
    info = dict(measured_waves=waves[2:],complete_single_wave=waves[2:]==[32],
                moved_in_api=sum(k!=l for k,l in zip(arrivals,dispatched)),
                measured_max_window_ms=max(latency),max_visible_span_ms=max(spread),
                max_timer_overrun_ms=max(overruns),configured_window_ms=wave.WAIT_MS,
                measured_core_span_ms=(core[-1]["queued"]-core[2]["queued"])/1e6,
                measured_host_dispatch_span_ms=(sent[-1]["dispatch"]-sent[2]["dispatch"])/1e6,
                all_queued_in_dispatch_order=True,verified_native_enqueues=len(core))
    return arrivals,dispatched,info


def audit(ctx,owner,role):
    result = read_arm(ctx,owner,role)
    root = owner.resolve(strict=True)/role
    plan = read(root/"ENTRY_PLAN.json")
    pin = plan["plugin_hashes"]["tw_wave.py"]
    folder = root/"q38_wave"
    api_pid,api,api_hash = stream(folder,"api",pin)
    core_pid,core,core_hash = stream(folder,"core",pin)
    check(len(list(folder.iterdir()))==2,"extra queue traces")
    workers = [json.loads((root/"q38_observe"/f"sample-{r}.jsonl").read_bytes().splitlines()[0])["pid"]
               for r in range(4)]
    check(len(set(workers+[api_pid,core_pid]))==6,"API, scheduler or worker process overlap")
    cases = dict(zip(map(wave.content,ctx.prompts),result["rows"]))
    arrivals,dispatched,info = validate(api,core,cases,ctx.length)
    first = list(dict.fromkeys(row[0] for frame in result["layout"] for row in frame))
    check(set(first)==set(cases) and first[:2]==list(cases)[:2],"worker prompt identity")
    result.update(arrivals=arrivals,dispatched=dispatched,first=first[2:])
    info.update(api_sha256=api_hash,core_sha256=core_hash,
                enqueue_vs_worker_first_seen=sum(k!=l for k,l in zip(dispatched,first[2:])))
    result["summary"]["admission"] = info
    return result


def compare(a,b,detail):
    report = observed.comparison(a,b,detail)
    exact = Counter()
    # Full emitted-token comparison, including the 512th token even when clipped.
    for left,right in zip(a["events"][2:],b["events"][2:]):
        check(len(left)==len(right)==512,"sampler gap")
        for x,y in zip(left,right):
            exact["tokens"] += 1
            exact["same_step_slot_offset"] += (x.step,x.slot,x.offset)==(y.step,y.slot,y.offset)
            exact["same_role"] += x.role==y.role
            if x.draft is not None or y.draft is not None:
                exact["proposed_in_either"] += 1
                exact["same_draft"] += x.draft==y.draft
                exact["same_acceptance"] += x.accepted==y.accepted
    report.update(visible_order_differences=sum(k!=l for k,l in zip(a["arrivals"],b["arrivals"])),
                  same_api_cohorts=a["summary"]["admission"]["measured_waves"]==
                                    b["summary"]["admission"]["measured_waves"] and
                                    a["dispatched"]==b["dispatched"],
                  same_actual_enqueue_order=a["dispatched"]==b["dispatched"],
                  same_worker_first_seen=a["first"]==b["first"],
                  same_sampler_layout=a["layout"]==b["layout"],measured_sampler_alignment=exact)
    return report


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
                  simultaneous_http=True,server_admission_changed=True,native_free_scheduling=False,
                  formal_performance=False,causal_attribution=False,same_schedule_certified=False,
                  numerical_gate_passed=False)
    if args.bobs:
        b = audit(ctx,args.bobs,"Bobs")
        result["Bobs"] = b["summary"]
        result["comparison"] = compare(a,b,args.detail)
    print(json.dumps(result,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()

"""Cross-check Q64 wave admission, depth-two activation and full sampler widths."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from types import SimpleNamespace

import audit_wave as base
import wave_depth_entry as entry
import q64_audit as original
from q64_audit import check, digest, read

ROWS = (7188,7314)
RESERVE = 8064*5120*2*6
VERIFY_OWNER = "tw19-dv64.85sd5iFi"
VERIFY_PIN = "b2093693eec82b327751c7827bdb7246ece902344228f1f98b85a8aeddb08779"


def implementation(ctx):
    """The variant's own pinned worker inspector checks all four TW modules."""
    pins = ctx.variant_pins
    return entry.q64.load(ctx.variant/"q64_audit.py",pins["q64_audit.py"])


def bind_arm(ctx):
    inspector = implementation(ctx)

    def verify_workers(root,pins,hits,mode):
        check(mode=="measure" and set(pins)==set(entry.COMMON).union(entry.TW),"operator inventory")
        subset = {k:pins[k] for k in entry.TW}
        check(all(value==ctx.variant_pins[k] for k,value in subset.items()),"deployment drift")
        return inspector.inspect_workers(root,subset,hits,mode)

    svc = SimpleNamespace(closed=original.closed,inspect_workers=verify_workers)
    read_arm = entry.private(base.observed.arm,entry=entry,svc=svc)
    return entry.private(base.audit,read_arm=read_arm)


def reserve(log,role):
    values = [int(s) for s in re.findall(r"weave-stream-workspace\s+(\d+)",log)]
    if role=="Aobs":
        check(not values,"unexpected TW workspace on Aobs")
    else:
        check(values and set(values)=={RESERVE},"wrong depth-two startup workspace")
    return dict(observed=values,expected_bytes=RESERVE if role=="Bobs" else 0)


def geometry(layout,steps,measured):
    check(0<len(steps)<len(layout) and len(steps)==measured,"missing sampling frames")
    suffix = layout[-len(steps):]
    widths,decode,eligible = Counter(),Counter(),Counter()
    for i,(rows,step) in enumerate(zip(suffix,steps),1):
        p,c,d,g = base.observed.geometry(rows,65536)
        check((p,c,d,g)==step and len(rows)==p+d and 0<p+d<=32 and
              0<c+g<=8064 and g<=2*d,"sampler-engine disagreement or replay")
        widths[p+d] += 1
        if d and not p:
            decode[d] += 1
        if p and d and 7168<=c+g<=8064 and (c+g)%2==0 and max(r[2] for r in rows)>256:
            eligible[c+g] += 1
    check(decode and sum(widths.values())==measured,"incomplete width accounting")
    return dict(sampler_steps_with_warmups=len(layout),measured_steps=measured,
                sampler_peak=max(widths),pure_decode_peak=max(decode),
                measured_widths=widths,pure_decode_widths=decode,
                eligible_rows=eligible,new_rows={n:eligible[n] for n in ROWS},
                eligible_count=sum(eligible.values()))


def audit(ctx,owner,role):
    run = bind_arm(ctx)(ctx,owner,role)
    root = owner.resolve(strict=True)/role
    log = "\n".join((root/f"server.{k}").read_text(errors="replace") for k in ("stdout","stderr"))
    summary = run["summary"]
    geo = geometry(run["layout"],run["steps"],summary["measured_steps"])
    engine = ctx.cap.geometry(log,32*65536)
    check(engine["excess_context_rows"]==0 and engine["warmup_context_rows"]==2*65536 and
          engine["steps"]==geo["measured_steps"] and engine["pure_decode_widths"]==geo["pure_decode_widths"]
          and geo["eligible_count"]==summary["eligible_steps"],"engine vs sampler histogram")
    pressure_file = root/"capacity.jsonl"
    samples = [json.loads(row) for row in pressure_file.read_bytes().splitlines()]
    stats = ctx.cap.pressure(samples)
    check(samples[0]["ns"]<=run["release"] and samples[-1]["ns"]>=max(x["end"] for x in run["rows"][2:])
          and stats["preemptions"] in (None,0),"pressure coverage or recompute")
    summary.update(depth_deployment=entry.VARIANT if role=="Bobs" else None,
                   workspace=reserve(log,role),memory_utilization=0.94,
                   geometry=geo,pressure=stats,pressure_sha256=digest(pressure_file),
                   sampled_peak_matches_sampler=stats["running_peak_sampled"]==geo["sampler_peak"])
    return run


def verified(ctx,owner):
    """Reopen the original independent Q64 boundary checks. No new device work."""
    owner = owner.resolve(strict=True)
    check(owner.parent==ctx.scope and owner.name==VERIFY_OWNER,"verify scope")
    original.closed(owner)
    root = owner/"candidate"
    plan = read(root/"ENTRY_PLAN.json")
    pins = {k:ctx.variant_pins[k] for k in entry.TW}
    check(plan["arm"]=="B" and plan["pins"]==ctx.pins and plan["base_env_sha"]==ctx.env_sha
          and plan["argv"]==entry.base.command(ctx,plan["port"]) and
          plan["plugin_hashes"]==pins and plan["plugin_env"]["Q38_WEAVE_MODE"]=="verify" and
          all(digest(root/"site"/k)==pin for k,pin in pins.items()) and
          read(root/"cleanup.json")==dict(pid=read(root/"pid.json")["pid"],server_exit=0),
          "Q64 verify launch or cleanup")
    svc = implementation(ctx)
    stats,_,hits = svc.client(ctx.h,ctx.cap,ctx.verifier,root,ctx.prompts,"candidate")
    workers = svc.inspect_workers(root,pins,hits,"verify")
    counts = Counter(hits)
    check(stats["eligible_steps"]==len(hits) and workers["same_input_boundary_checks"]==4*63*3*len(hits),
          "incomplete boundary proof")
    return dict(owner=owner.name,plan_sha256=digest(root/"ENTRY_PLAN.json"),
                workers=workers,checked_rows=counts,new_rows={n:counts[n] for n in ROWS})


def proof(ctx,owner=None):
    """Bind the independent boundary report without crediting its checks to this run."""
    path = ctx.variant/"tw19-dv64.json"
    check(not path.is_symlink() and digest(path)==VERIFY_PIN,"frozen Q64 verify report")
    receipt = read(path)
    stats = receipt["B"]
    workers = receipt["workers"]
    counts = {int(k):v for k,v in stats["selected_rows"].items()}
    check(receipt["owner"]==VERIFY_OWNER and receipt["mode"]=="verify" and
          receipt["plugin_hashes"]=={k:ctx.variant_pins[k] for k in entry.TW} and
          receipt["prompts_sha"]==original.FROZEN and
          stats["eligible_steps"]==sum(counts.values())==274 and
          stats["pressure"]["running_peak_sampled"]==11 and
          workers["observed_steps_per_rank"]==274 and
          workers["same_input_boundary_checks"]==4*63*3*274==207144 and
          (counts[7188],counts[7314])==(106,14),"Q64 verified row coverage")
    if owner:
        raw = verified(ctx,owner)
        check(raw["checked_rows"]==counts and raw["workers"]==workers,"reopened verify drift")
    return dict(owner=VERIFY_OWNER,report_sha256=VERIFY_PIN,checked_rows=counts,
                new_rows={n:counts[n] for n in ROWS},prior_boundary_checks=207144,
                raw_reopened=bool(owner),coverage_only=True)


def compare(a,b,detail):
    report = base.compare(a,b,detail)
    arms = [r["summary"] for r in (a,b)]
    report.update(sampler_peaks=[s["geometry"]["sampler_peak"] for s in arms],
                  pure_decode_peaks=[s["geometry"]["pure_decode_peak"] for s in arms],
                  running_peaks_sampled=[s["pressure"]["running_peak_sampled"] for s in arms],
                  new_rows_A_B={n:[s["geometry"]["new_rows"][n] for s in arms] for n in ROWS})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    entry.options(parser)
    parser.add_argument("--aobs",required=True,type=Path)
    parser.add_argument("--bobs",type=Path)
    parser.add_argument("--verified",type=Path,help="Prior depth-two Q64 verify owner")
    parser.add_argument("--detail",action="store_true")
    args = parser.parse_args()
    ctx = entry.setup(args.helpers,args.length,args.frozen)
    a = audit(ctx,args.aobs,"Aobs")
    result = dict(length=args.length,output=512,bs=32,Aobs=a["summary"],slot_base=0,token_base=1,
                  simultaneous_http=True,server_admission_changed=True,native_free_scheduling=False,
                  formal_performance=False,causal_attribution=False,same_schedule_certified=False,
                  numerical_gate_passed=False)
    coverage = proof(ctx,args.verified)
    result["prior_boundaries"] = coverage
    if args.bobs:
        b = audit(ctx,args.bobs,"Bobs")
        result["Bobs"] = b["summary"]
        result["comparison"] = compare(a,b,args.detail)
        tested = set(coverage["checked_rows"])
        result["rows_without_prior_coverage"] = sorted(set(b["summary"]["geometry"]["eligible_rows"])-tested)
    print(json.dumps(result,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()

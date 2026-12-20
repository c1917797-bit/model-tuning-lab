"""Cross-check a sealed 64K three-piece ALT22 + live-index VTC deployment.

Run after the unmodified Q64 report generator and full evidence verification:
  stack64_coverage22.py projection OWNER Q64_REPORT_JSON > PROJECTION_JSON
  DEPLOY/vtc22_audit.py OWNER PROJECTION_JSON > VTC_SUMMARY_JSON
  stack64_coverage22.py OWNER Q64_REPORT_JSON VTC_SUMMARY_JSON

Keep this helper and its three source dependencies outside the deployment.
A timing report proves coverage only. No raw requests are emitted.
"""
from collections import Counter
import json
from pathlib import Path
import re
import sys

import q64_audit as qa
import stack22_coverage as stack
from vtc22_coverage import align, blob, frames, integer, PAT, read, require, rows, sha

SITE = stack.SITE
LIVE = "c3eee4577cc272ca7d73d13637fb1a01c12f89930b204293e3ea6611b3d3a9d8"
AUDIT = "6dc3816af77b09a9f1fd21a724e68e11c7f5b65450fa159c93bb6a7cf15bd303"
CAP = "bb59ac2d69953b766ba598706f0b8595eddafbdcb4d76b8481e91e210b6ffd7b"
MP = "72a7e1d54dc00076aa1e3f2f1a02c0ee5e19c804942367c532de3c10165ccfca"
for module, pin in (
    (stack, "b9f519351b6210362ccb3d5e0b691e255aec435422924e9f31524ebcae02f158"),
    (qa, "4d91224c28c40eee0e5d59e54bf9ad5aa157847ddef361b8bb9f7625a2f547e4"),
):
    require(sha(blob(Path(module.__file__)).replace(b"\r\n", b"\n")) == pin, "audit source drift")


def canonical(obj):
    return json.loads(json.dumps(obj,allow_nan=False))


def split(log):
    """Use exactly the two sequential warmup boundaries from capacity_q64."""
    parsed = [tuple(map(int,m)) for m in PAT.findall(log)]
    require(len(parsed)==len(re.findall(r"Iteration\(\d+\):",log))==len(re.findall(qa.PATTERN,log)),
            "missing or malformed engine iteration")
    starts = [i for i,f in enumerate(parsed) if f[2] and
              (not i or (not parsed[i-1][2] and parsed[i-1][3]>0))]
    require(len(starts)>=3 and starts[0]==0, "missing measured boundary")
    warm = parsed[:starts[2]]
    tail = parsed[starts[2]:]
    require(all(p+d==1 and (p or g<=2) for _,p,c,d,g in warm), "unexpected warmup")
    stats = dict(steps=len(tail),context_rows=sum(f[2] for f in tail),
                 warmup_context_rows=sum(f[2] for f in warm))
    require(stats["context_rows"]==32*65536, "Q64 context drift")
    hits, timing = qa.timeline(log, stats)
    # The validated warmups cannot contain a GDN mixed step or a replay.
    candidates, selected, replay, mixed, kinds = frames(log)
    require(selected==hits and replay==canonical(timing["generation_replays"])
            and mixed==timing["mixed_steps"], "independent timeline disagreement")
    return candidates, hits, canonical(timing), stats, kinds


def projection_worker(trace, rank, mode, hits):
    verify = mode=="verify"
    raw = blob(trace/f"rank-{rank}.jsonl")
    head,*events = rows(raw)
    pid = head["pid"]
    require(integer(pid) and pid>0 and head["rank"]==rank and head["physical"]==rank+2
            and head["verify"] is verify and head["source"]==SITE["tw_live.py"]
            and head["core"]==SITE["tw_lean.py"] and head["capture"]==SITE["tw_capture.py"]
            and head["reference"]==SITE["tw_stream.py"] and head["buffers"]==6
            and head["restore"]=="select", "projection worker identity")
    expected = hits if verify else hits[:1]
    require(len(events)==len(expected), "projection coverage")
    for j,(r,n) in enumerate(zip(events,expected),1):
        require((r["step"],r["n"],r["calls"],r["k"])==(j,n,63,((n+576)//1152)*384),
                "projection shape or cut")
        if verify:
            require(r["checks"]==r["input_checks"]==189 and r["failed"]==r["input_failed"]==[],
                    "ALT input or boundary mismatch")
        else:
            require(not ({"checks","failed","input_checks","input_failed"} & r.keys()),
                    "timed projection performed verification")
    return pid, sha(raw), events


def reopen(root, mode):
    """Supplement, never replace, q64_live.reopen's SSE and manifest checks."""
    verify = mode=="verify"
    b = root/"candidate"
    trace = b/"q38_weave"
    require(mode in ("verify","measure") and
            all(p.is_dir() and not p.is_symlink() for p in (root,b,b/"site",trace)),
            "mode or owner paths")
    qa.closed(root)
    pid = read(b/"pid.json")
    require(pid["start_ticks"]>0 and read(b/"cleanup.json")==dict(pid=pid["pid"],server_exit=0),
            "unclean service")
    plan = read(b/"ENTRY_PLAN.json")
    spec = dict(plugins=[dict(key="q38_weave",module="tw_live",files=list(SITE),
                               env={"Q38_WEAVE_MODE":mode,"Q38_WEAVE_DIR":"$TRACE"})])
    require(plan["arm"]=="B" and plan["spec"]==spec and plan["plugin_hashes"]==SITE
            and plan["launcher_sha"]==LIVE and plan["auditor_sha"]==AUDIT and plan["mp_sha"]==MP
            and plan["baseline"]==qa.BASELINE and plan["baseline_manifest"]==qa.A_LIST
            and plan["pins"]["prompts"]==qa.FROZEN and plan["pins"]["launcher"]==CAP
            and plan["input_override"]==[32768,65536] and plan["ceiling"]==8064
            and plan["simultaneous"] is True and plan["profiling"] is False
            and plan["formal_comparison"] is False and (plan["verification"] is None)==verify
            and all(sha(blob(b/"site"/k))==pin for k,pin in SITE.items()),
            "Q64 launch or plugin drift")
    logs = [blob(b/("server."+k)) for k in ("stdout","stderr")]
    candidates,hits,timing,stats,kinds = split("\n".join(x.decode(errors="replace") for x in logs))
    pids, hashes, first = [], {}, None
    for rank in range(4):
        pid,digest,events = projection_worker(trace,rank,mode,hits)
        require(pid not in pids and (first is None or first==events), "worker PID or row disagreement")
        pids.append(pid)
        hashes[f"rank-{rank}.jsonl"] = digest
        first = events
    observed = len(first)
    workers = dict(mode=mode,trace_sha256=hashes,observed_steps_per_rank=observed,
                   observed_layers_per_rank=63*observed,first_hit_only=not verify,
                   same_input_boundary_checks=4*189*observed if verify else 0,
                   boundary_scope=["res2","norm2","q"] if verify else [])
    return dict(plan=plan,pids=pids,trace=trace,workers=workers,hits=hits,candidates=candidates,
                timing=timing,stats=stats,kinds=kinds,engine_sha256=[sha(x) for x in logs])


def receipt(root, report_path):
    payload = blob(report_path)
    report = json.loads(payload)
    mode = report["mode"]
    obj = reopen(root,mode)
    a,b,w = report["A"],report["B"],obj["workers"]
    require(report["owner"]==root.name and report["formal_comparison"] is False
            and report["diagnostic_only"] is True and report["plugin_hashes"]==SITE
            and report["prompts_sha"]==qa.FROZEN and report["workers"]==w
            and report["verification"]==obj["plan"]["verification"]
            and re.fullmatch("[0-9a-f]{64}",report["manifest_sha256"])
            and a["arm"]=="native" and b["arm"]=="candidate"
            and a["warm_apc"]==b["warm_apc"] and a["measured_apc"]==b["measured_apc"]==0
            and a["peak_http_inflight"]==b["peak_http_inflight"]==32
            and a["geometry"]["excess_context_rows"]==b["geometry"]["excess_context_rows"]==0
            and b["geometry"]["capture_reported"] and b["geometry"]["graph_logged"]
            and all(b["geometry"][k]==x for k,x in obj["stats"].items())
            and all(b[k]==x for k,x in obj["timing"].items())
            and 0.90<b["step_s"]/b["wall_s"]<1.02, "Q64 report drift")
    require(0<=report["measured_exact"]<=32 and
            0<=report["exact_streams"]-report["measured_exact"]<=2 and
            len(report["first_differences"])==34-report["exact_streams"], "HTTP totals")
    if mode=="verify" and "verify_budget" in report:
        require(report["verify_budget"]==read(root/"candidate"/"Q64_VERIFY_BUDGET.json"),
                "budget receipt drift")
    out = dict(owner=root.name,mode=mode,pins=SITE,eligible_steps=len(obj["hits"]),
               selected_rows=sorted(set(obj["hits"])),total_mixed=b["mixed_steps"],
               generation_replays=b["generation_replays"],report_sha256=sha(payload),
               structural_hits_per_rank=w["observed_layers_per_rank"],
               boundary_checks=w["same_input_boundary_checks"],
               actual_input_checks=w["same_input_boundary_checks"],
               true_same_input_check=mode=="verify",formal=False,
               measured_http_exact=report["measured_exact"],exact_streams=report["exact_streams"])
    return obj, out


def projection(owner, report_path):
    return receipt(Path(owner),Path(report_path))[1]


def direct(root, obj):
    folder = obj["trace"]/"vtc22"
    files = [folder/f"vtc22-{i}.jsonl" for i in range(4)]
    require(not folder.is_symlink() and folder.is_dir() and set(folder.iterdir())==set(files),
            "VTC worker set")
    mode = obj["workers"]["mode"]
    hashes, first = {}, None
    for rank,path in enumerate(files):
        raw = blob(path)
        events = stack.check_worker(raw,rank,mode,obj["pids"][rank])
        require(first is None or events==first, "VTC rank disagreement")
        first = events
        hashes[path.name] = sha(raw)
    matched = align(obj["candidates"],first)
    mandatory = {i for i,*_,must in obj["candidates"] if must}
    fallback, shapes, covered = Counter(), Counter(), set()
    for r in first:
        fallback.update(r["fallback"])
        if r["hits"]:
            label = ",".join(map(str,r["shape"]))
            shapes[label] += len(r["hits"])
            covered.update((label,layer) for layer in r["hits"])
    count = sum(shapes.values())
    require(count>0, "zero direct writes")
    complete = sum(len(r["hits"])==48 for r in first)
    summary = dict(owner=root.name,mode=mode,steps=len(first),completed_steps=complete,
                   direct_calls=4*count,verified_calls=4*sum(r["checked"] for r in first),
                   shape_layer_counts_per_rank=dict(shapes),fallback_per_rank=dict(fallback),
                   readbacks_per_rank=sum(r["readbacks"] for r in first),sha256=hashes,formal=False)
    detail = dict(pids=obj["pids"],engine_classes_including_warmups=obj["kinds"],
                  engine_steps=matched,mandatory_steps=len(mandatory),
                  mandatory_direct_calls_per_rank=sum(len(r["hits"]) for i,r in zip(matched,first)
                                                       if i in mandatory),
                  optional_not_observed=[i for i,*_ in obj["candidates"] if i not in matched],
                  coverage_pct=100*count/(48*len(first)),all_observed_edges_direct=complete==len(first),
                  engine_sha256=obj["engine_sha256"],
                  projection_worker_sha256=obj["workers"]["trace_sha256"])
    return summary,detail,covered


def inspect(owner, report_path, direct_path):
    root = Path(owner)
    obj, projected = receipt(root,Path(report_path))
    payload = blob(Path(direct_path))
    summary,detail,covered = direct(root,obj)
    require(json.loads(payload)==summary,"VTC audit drift")
    result = dict(**summary,**detail,projection=projected,direct_sha256=sha(payload),
                  diagnostic_only=True,proof_scope="same-input outputs and ALT inputs"
                  if summary["mode"]=="verify" else "execution coverage only")
    if summary["mode"]=="measure":
        proof = obj["plan"]["verification"]
        name = proof["owner"]
        require(name and name not in (".","..",root.name) and Path(name).name==name
                and proof["plugin_hashes"]==SITE and re.fullmatch("[0-9a-f]{64}",proof["manifest_sha256"]),
                "verification binding")
        previous = root.parent/name
        verification = reopen(previous,"verify")
        _,_,prior = direct(previous,verification)
        missing = sorted(covered-prior)
        gaps = sorted(set(obj["hits"])-set(verification["hits"]))
        result.update(verification_owner=name,unverified_projection_rows=gaps,
                      unverified_vtc_shapes=sorted({shape for shape,_ in missing}),
                      unverified_vtc_shape_layer_count=len(missing),
                      prior_shape_coverage_complete=not (missing or gaps))
    return result


if __name__=="__main__":
    if len(sys.argv)!=4:
        raise SystemExit("usage: stack64_coverage22.py [projection] OWNER Q64_REPORT_JSON [VTC_SUMMARY_JSON]")
    if sys.argv[1]=="projection":
        answer = projection(*sys.argv[2:])
    else:
        answer = inspect(*sys.argv[1:])
    print(json.dumps(answer,sort_keys=True,allow_nan=False))
    if answer.get("prior_shape_coverage_complete") is False:
        raise SystemExit(2)

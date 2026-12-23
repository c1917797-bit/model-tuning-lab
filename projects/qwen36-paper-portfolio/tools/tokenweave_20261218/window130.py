"""Read the fixed UTC day ending at the S130 entry scan. No accelerator use.

Durations are wall intervals between owner timestamps, not AICore activity.
Only tw* paper owners count. No information about unrelated jobs is exported.
"""
from collections import Counter
import datetime as dt
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys


END = 1798008692
BEGIN = END - 86400
BOOT = "c8932133-701b-41a3-85ff-80c7036e788c"
Q32 = ("tw26c32/tw26-cm.json", "f633df0fafdc2393b9c0009509c77ee642fdaef9b7b2543e83fd918aa3cb18fd")
Q64 = ("tw53-timing.IG1UuPCn/http.json", "2da75282ff6683b0e1eb5d1d29ad7ca14e46cd24a9b44ae13d2786a341070ea0")
OLD = ("tw26c64/tw26-lm.json", "67891fdbfce4d2fa1699e96c0242298deb29c8bd71addeffa7780047b02f24f9")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def raw(path):
    require(path.is_file() and not path.is_symlink(), path.name)
    return path.read_bytes()


def ts(path):
    return int(dt.datetime.fromisoformat(raw(path).decode().strip()).timestamp())


def read(path):
    return json.loads(raw(path))


def utc(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat()


def group(path):
    if (path/"results").is_dir():
        require(not list(path.glob("*/ENTRY_PLAN.json")), "replay plus service")
        return "projection_or_kernel"
    plan, = path.glob("*/ENTRY_PLAN.json")
    doc = read(plan)
    role = plan.parent.name
    plugins = [x["key"] for x in doc.get("spec", {}).get("plugins", [])]
    mode = doc.get("plugin_env", {}).get("Q38_WEAVE_MODE")
    require(not doc.get("formal_comparison"), "formal comparison found")
    if "q38_observe" in plugins:
        require(role in ("Aobs", "Bobs"), "unrecognized observer")
        return role
    if path.name.startswith("tw57-q1") and not plugins:
        return "accuracy_smoke"
    require(role == "candidate" and plugins == ["q38_weave"] and doc["simultaneous"]
            and mode in ("measure","verify"), "unrecognized service")
    if mode == "measure":
        require(not doc["profiling"], "profiled")
    return mode


def accounting(scope):
    completed, incomplete, singles = [], [], []
    for path in sorted(scope.glob("tw[0-9]*.*")):
        if path.is_symlink() or not (path/"started_target_clock").is_file():
            continue
        start = ts(path/"started_target_clock")
        if start >= END:
            continue
        done = path/"ended_target_clock"
        if not done.exists() and start < BEGIN:
            continue
        end = ts(done) if done.is_file() else None
        if end is not None and end <= BEGIN:
            continue
        if ".physical-" in path.name:
            require(end is not None and start <= end <= END, "unclosed single")
            singles.append([path.name,start,end])
            continue
        tag, nonce = path.name.split(".")
        require(re.fullmatch(r"[a-zA-Z0-9]{8}", nonce), "owner suffix")
        scheduler, = [p for p in (scope/".main-state").glob("tp4-"+tag+".*")
                      if (p/"admission.json").is_file() and (p/"native_exit.json").is_file()]
        adm, close = read(scheduler/"admission.json"), read(scheduler/"native_exit.json")
        require(adm["boot_id"] == BOOT and adm["mode"] == "tp4", "scheduler identity")
        if end is None:
            require(tag == "tw29-stridep" and close["status"] == 75
                    and not (path/"exit_code").exists(), "unexpected open owner")
            incomplete.append([path.name, scheduler.name, close["status"]])
            continue
        require(BEGIN <= start <= end <= END and close["status"] == int(raw(path/"exit_code")),
                "partial or different status "+tag)
        require(abs((end-start) - (close["target_boottime"]-adm["at_boottime"])) < 5,
                "scheduler duration "+tag)
        completed.append([start,end,path.name,group(path),close["status"]])
    completed.sort()
    require(all(b[0]>=a[1] for a,b in zip(completed,completed[1:])), "overlapping TP4")
    time, counts, rc = Counter(), Counter(), Counter()
    for a,b,_,label,code in completed:
        time[label] += b-a
        counts[label] += 1
        rc[code] += 1
    measure, = [x for x in completed if x[3] == "measure"]
    require(measure[2]=="tw53-m1.wDAnx3gO","unbound measure")
    after = [x for x in completed if x[0]>=measure[1]]
    fingerprint = lambda v: sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
    return dict(begin_utc=utc(BEGIN),end_exclusive_utc=utc(END),tp4=len(completed),
                by_kind=counts,owner_wall_seconds=time,exit_counts=rc,
                total_seconds=sum(time.values()),tp4_index=fingerprint(completed),
                observer_share=(time["Aobs"]+time["Bobs"])/sum(time.values()),
                last_timing_end=utc(measure[1]),after_jobs=len(after),
                after_seconds=sum(x[1]-x[0] for x in after),
                after_observer_seconds=sum(x[1]-x[0] for x in after if x[3] in ("Aobs","Bobs")),
                single_jobs=len(singles),single_seconds=sum(b-a for _,a,b in singles),
                single_index=fingerprint(singles),excluded=incomplete)


def pinned(d, key):
    blob=raw(d/key[0])
    require(sha256(blob).hexdigest()==key[1], "timing receipt")
    return json.loads(blob)


def metrics(doc, hits):
    a,b = doc["A"],doc["B"]
    for row in a,b:
        require(math.isclose(row["output_tok_s"]*row["wall_s"],16384,abs_tol=1e-5), "clock")
    gap=b["wall_s"]-a["wall_s"]/1.30
    return dict(native=a["output_tok_s"],candidate=b["output_tok_s"],
                gap_seconds=gap,cycle_ms=1000*gap/(15*hits),
                plus_pct=100*(b["output_tok_s"]/a["output_tok_s"]-1))


def review(d):
    require(d.is_absolute() and d.resolve(strict=True)==d, "original directory")
    a,b,old = (pinned(d,k) for k in (Q32,Q64,OLD))
    require(b["prompts_sha"] == old["prompts_sha"] and
            all(b["A"][k]==old["A"][k] for k in ("wall_s","output_tok_s","ttft_ms","tpot_ms","e2e_ms"))
            and b["measured_exact"]==old["measured_exact"]==5, "baseline changed")
    result=accounting(d.parent)
    result.update(Q32=metrics(a,68),Q64=metrics(b,273),formal_pairs_added=0,
                  old64=old["B"]["output_tok_s"],
                  gain_vs_old64=100*(b["B"]["output_tok_s"]/old["B"]["output_tok_s"]-1),
                  first32_measure_end=utc(ts(d.parent/"tw26-cm.0sA8Nq8d"/"ended_target_clock")),
                  time_is_npu_utilization=False,accuracy_claim=False)
    return result


if __name__=="__main__":
    print(json.dumps(review(Path(sys.argv[1])),sort_keys=True,allow_nan=False))

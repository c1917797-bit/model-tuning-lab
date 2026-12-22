"""Reopen the original S41 diagnostics without starting a service or using a card.

python3 -B coverage43.py "$H" tw41-c3 B
python3 -B coverage43.py "$H" tw41-c3 R

H is the sealed S41 helper directory, not an owner. R rechecks both owners.
Use the original Python environment. Only aggregate counts and evidence digests
are exported. Exit 2 retains a failed replay or missing measured FULL coverage.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

LENGTH = 65536
LAUNCH = "c370ffe18bf5f50ac16aa54666c793ef72caec4b54982676fbcb42b82dbb25eb"
PROOF = "cad33a1adc7b40c7c1b4847446be0dc7e97a1cfc5b1dfccaa536d476aef1f6e8"
SOURCES = {
    "observe41.py":"c5f5ad646af83ec1a8118dd87c9669b5299aa1c89566651aeb54dfa37f0e46c5",
    "cache41.py":"e572e0e870abdc602e6533488f53a2949250a0dfb2beaacd98b5d4e2d6b54b0b",
    "cache41_probe.py":"75f8f902f2b410e4d3dd9b4e9c96710861255be822eb72c20750a8bdb789c9cf",
}


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return sha256(data).hexdigest()


def blob(path):
    need(path.is_file() and not path.is_symlink(), "invalid evidence file")
    return path.read_bytes()


def listing(folder, path, full=False):
    """Recheck the original list, including membership, without following links."""
    data = blob(path)
    entries = {}
    for line in data.decode().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)",line)
        need(match, "checksum syntax")
        name = Path(match[2])
        target = folder/name
        need(".." not in name.parts and folder in target.parents and
             target.resolve(strict=True) == target and target not in entries, "checksum scope")
        need(target.is_file(), "missing checksum target")
        h = sha256()
        with target.open("rb") as stream:
            for block in iter(lambda:stream.read(1<<20),b""):
                h.update(block)
        need(h.hexdigest() == match[1], "checksum drift")
        entries[target] = match[1]
    need(entries, "empty checksum list")
    if full:
        tree = list(folder.rglob("*"))
        need(all(not p.is_symlink() for p in tree) and
             set(entries) == {p for p in tree if p.is_file()}, "incomplete owner list")
    return sha(data), entries


def rerun(h, case, owner, candidate, name, saved, status):
    d = h.parent
    work = d/"tw38-oracle.PYEzbwtI"
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0,1,2,3",
               PYTHONPATH=os.pathsep.join(map(str,(work,d/"tw19wd",d/"tw22paper"))))
    need(name in ("plan","audit") and case in ("B","R"), "diagnostic operation")
    args = [sys.executable,"-B",h/"observe41.py",name,case,"--work",work,
            "--proof",work/"tw38-lv-proof.json","--pin",PROOF]
    if case == "R":
        args += ["--candidate",candidate]
    if name == "audit":
        args += ["--owner",owner]
    original = blob(saved)
    proc = subprocess.run(args,cwd=h,env=env,capture_output=True,check=False)
    need(proc.returncode == status and proc.stdout == original, "S41 "+case+" "+name+" drift")
    return json.loads(original),sha(original)


def identities(root):
    keys = {}
    for cohort,n in (("warmup",2),("request",32)):
        for i in range(n):
            req = json.loads(blob(root/"client"/f"{cohort}-{i:02}"/"request.json"))
            ids = req["prompt"]
            need(len(ids) == LENGTH, "prompt length")
            key = sha(struct.pack("<65536I",*ids))
            need(key not in keys, "duplicate prompt")
            keys[key] = "warmup" if cohort=="warmup" else "measured"
    return keys


def _bucket():
    return dict(steps=Counter(), pure_decode=Counter(FULL=0,NONE=0),
                pure_decode_widths={"FULL":Counter(),"NONE":Counter()},
                emitted=0, ranks=[Counter() for _ in range(4)])


def scan(frames, records, cohorts):
    """Use prompt identity and completed outputs, independently of the trace split."""
    result = {k:_bucket() for k in ("warmup","measured")}
    previous, progress = {}, Counter()
    need(len(records)==4 and all(len(r)==len(frames)>0 for r in records), "rank coverage")
    for i, frame in enumerate(frames):
        rows, outputs = frame["rows"],frame["results"]
        phases = {cohorts[row[0]] for row in rows}
        need(len(phases)==1 and frame["step"]==i+1 and len(rows)==len(outputs)
             and len({r[0] for r in rows})==len(rows), "step cohort or placement")
        phase = phases.pop()
        need(phase=="measured" or not result["measured"]["steps"], "late warmup")
        group = result[phase]
        prefill = sum(start<LENGTH for _,start,_,_ in rows)
        kind = "prefill" if prefill==len(rows) else "mixed" if prefill else "pure_decode"
        group["steps"][kind] += 1
        layout = sha(json.dumps([row[:3] for row in rows],separators=(",",":")).encode())
        mode = records[0][i]["mode"]
        for rank, trace in enumerate(records):
            item = trace[i]
            need(item["step"]==i+1 and item["layout"]==layout and item["mode"]==mode
                 and type(item["replay"]) is int and (mode,item["replay"]) in (("FULL",1),("NONE",0))
                 and len(item["sequence"])==len(rows), "actual graph or layout")
            stats = group["ranks"][rank]
            stats["shared_base_steps"] += int(item["shared_bases"]>0)
            stats["replay_calls"] += item["replay"]
            last = last_conv = None
            for (key,start,q,count),(ids,depth) in zip(rows,item["sequence"]):
                need(len(ids)==(1 if start<LENGTH else q) and
                     (not count or depth in (1,2)), "active SSM width")
                if last is not None:
                    stats["across_request_forward_adjacent"] += int(ids[0]==last+1)
                    stats["conv_forward_adjacent"] += int(ids[0]==last_conv+1)
                last, last_conv = ids[-1],ids[0]
                if len(ids)==2:
                    stats["two_slot_rows"] += 1
                    stats["within_request_forward_adjacent"] += int(ids[1]==ids[0]+1)
                    stats["within_request_reverse_adjacent"] += int(ids[1]==ids[0]-1)
                if start < LENGTH:
                    need(depth==0, "prefill with speculative depth")
                    continue
                need(key in previous and start==LENGTH+progress[key]-1, "decode cursor")
                prev_step,expected,origin = previous[key]
                stats["decode_rows"] += 1
                if not depth:
                    stats["plain_no_depth"] += 1
                    continue
                stats["after_"+origin] += 1
                stats["expected_"+str(expected)] += 1
                stats["observed_"+str(depth)] += 1
                stats["prior_mismatch"] += int(depth!=expected)
                stats["nonconsecutive_steps"] += int(i!=prev_step)
        if kind=="pure_decode":
            group["pure_decode"][mode] += 1
            group["pure_decode_widths"][mode][len(rows)] += 1
        for (key,start,q,count),out in zip(rows,outputs):
            if start+q<LENGTH:
                continue
            # A rejected draft advances one position, an accepted draft advances two.
            # Ignore a clipped bonus for output counting. No later read exists for it.
            depth = 1+int(out[1] is True)
            need(out[0]==depth and progress[key]<512 and
                 (type(out[1]) is bool if count else out[1] is None), "sample outcome")
            origin = ("prefill" if start<LENGTH else "direct" if not count else
                      "accepted" if out[1] else "rejected")
            take = min(512-progress[key],depth)
            progress[key] += take
            group["emitted"] += take
            previous[key] = (i+1,depth,origin)
    need(set(progress)==set(cohorts) and all(n==512 for n in progress.values()), "output coverage")
    return result


def read_traces(root, audit):
    observed, cache = audit["observed"],audit["cache_summary"]
    traces, frames = [],None
    for i in range(4):
        sampler = root/"q38_observe"/f"sample-{i}.jsonl"
        path = root/"q38_cache41"/f"rank-{i}.jsonl"
        data, raw = blob(sampler),blob(path)
        need(sha(data)==observed["trace_sha256"][sampler.name] and
             sha(raw)==cache["trace_sha256"][path.name], "raw trace drift")
        head,*samples = map(json.loads,data.splitlines())
        start,*records = map(json.loads,raw.splitlines())
        need(head["pid"]==start["pid"] and head["rank"]==start["rank"]==i
             and head["source"]==start["source"]==audit["observer"]
             and start["candidate"]==(root.name=="Bobs"), "worker binding")
        if i==0:
            frames = samples
        else:
            need(len(frames)==len(samples) and all(f["rows"]==s["rows"]
                 for f,s in zip(frames,samples)), "rank sampler drift")
        traces.append(records)
    result = scan(frames,traces,identities(root))
    measured = result["measured"]
    totals = cache["totals_over_ranks"]
    stats = [r for bucket in result.values() for r in bucket["ranks"]]
    need(sum(measured["steps"].values())==observed["measured_steps"]
         and measured["steps"]["mixed"]==observed["mixed_steps"]
         and measured["emitted"]==observed["measured_tokens"]==32*512
         and result["warmup"]["emitted"]==2*512
         and len(frames)==cache["steps"]
         and 4*sum(bucket["pure_decode"]["FULL"] for bucket in result.values())==totals["full_decode"]
         and sum(s["prior_mismatch"] for s in stats)==totals.get("prior_mismatches",0)
         and sum(s["observed_1"]+s["observed_2"] for s in stats)==totals["spec_rows"]
         and sum(s["replay_calls"] for s in stats)==totals["full"], "summary drift")
    return result


def phase(h, prefix, case, candidate=None):
    tag = prefix+case.lower()
    owners = list(h.parent.parent.glob(tag+".*"))
    need(len(owners)==1 and owners[0].is_dir() and not owners[0].is_symlink(), "owner inventory")
    owner = owners[0]
    need(blob(owner/"exit_code").strip()==b"0", "incomplete MAIN owner")
    list_pin,_ = listing(owner,h/(owner.name+".evidence"),full=True)
    status = int(blob(h/(tag+"-exit")))
    need(status==0 or case=="R" and status==2, "unfinished audit")
    plan_path = h/(tag+"-plan.json")
    if case=="B":
        need(blob(plan_path)==blob(h/"plan-B.json"), "initial B plan")
    plan, plan_pin = rerun(h,case,owner,candidate,"plan",plan_path,0)
    report, audit_pin = rerun(h,case,owner,candidate,"audit",h/(tag+"-audit.json"),status)
    need(report["owner"]==owner.name and report["arm"]==plan["arm"]==case and
         report["sources41"]==plan["sources41"] and all(report["sources41"][k]==v
         for k,v in SOURCES.items()) and report["observer"]==plan["observer"] and
         report["formal"] is False and report["free_pair"] is False, "audit identity")
    if case=="R":
        need(report["source"]==candidate.name and report["replay_exact"] is (status==0)
             and report["binding"]==plan["binding"], "ordered replay binding")
    coverage = read_traces(owner/("Bobs" if case=="B" else "Aobs"),report)
    summary = dict(coverage=coverage, main_sha256=sha(blob(owner/"SHA256SUMS")),
                   listing_sha256=list_pin, audit_sha256=audit_pin, plan_sha256=plan_pin,
                   measured_full_observed=coverage["measured"]["pure_decode"]["FULL"]>0,
                   prior_depth_exact=report["cache_summary"]["prior_depth_exact"])
    return owner,report,summary


def inspect(h, prefix, case):
    need(re.fullmatch(r"tw41-c[0-9]+",prefix) and case in ("B","R") and
         not h.is_symlink(), "helper or phase")
    h = h.resolve(strict=True)
    launch,entries = listing(h,h/"launch.sha256")
    need(launch==LAUNCH and all(entries.get(h/k)==v for k,v in SOURCES.items()),
         "unverified S41 sources")
    b, prior, left = phase(h,prefix,"B")
    out = dict(launch_sha256=launch, B=left, paired=case=="R", performance_credit=False,
               cross_step_read_credit=False, free_pair=False, full_state_credit=False,
               graph_scope="UpdatableGraph.replay during target forward only",
               adjacency_scope="first GDN metadata group only, by rank",
               cache_scope="active post-forward target rows, no draft model or graph internals")
    scopes = [left]
    if case=="R":
        _, replay, right = phase(h,prefix,"R",b)
        need(replay["candidate_cache"]==prior["cache_summary"] and
             replay["Bobs"]==prior["observed"], "candidate changed across audits")
        scopes.append(right)
        out.update(R=right,replay_exact=replay["replay_exact"],cache_exact=replay["cache"]["exact"])
    out["coverage_ok"] = all(s["measured_full_observed"] and s["prior_depth_exact"] is True
                             for s in scopes)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("helpers",type=Path)
    parser.add_argument("prefix")
    parser.add_argument("case",choices=("B","R"))
    a = parser.parse_args()
    report = inspect(a.helpers,a.prefix,a.case)
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    if not report["coverage_ok"] or report.get("replay_exact") is False:
        raise SystemExit(2)


if __name__=="__main__":
    main()

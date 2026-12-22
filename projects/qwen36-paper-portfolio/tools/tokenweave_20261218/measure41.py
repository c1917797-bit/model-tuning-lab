"""Independent S38 candidate/measure receipt checks. No plan, service or device.

From W, with PYTHONPATH="$W:$D/tw22paper" (keep the deployment off sys.path):
  python3 -B "$J/measure41.py" prior "$W"
  python3 -B "$J/measure41.py" audit "$W" "$owner" [--report "$original_http"]
      [--lists "$W/site"] [--reports "$new_directory"]

Both subcommands re-open the frozen tw38-lv verify evidence. The first
retains that owner's HTTP exit 2. audit returns 2 for a new free HTTP or
coverage failure. An exit 0 only describes complete diagnostic evidence.
No KV, GDN state, free-order stability or formal performance admission.
"""
import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import proof38 as p
from proof38 import read, digest, require

PROOF_CODE = "82a667c244ccdb4c5e8266ba707790cb3e5f2f6ccd1ce3ba98e9463f87ed1983"
VERIFY = "tw38-lv.auRzbUnF"
PROOF = "cad33a1adc7b40c7c1b4847446be0dc7e97a1cfc5b1dfccaa536d476aef1f6e8"
HTTP = "504dbf169b07503d35f55890342238ae862a3474a054540696329cf6e037d57c"
EVIDENCE = "22445501f0a687047132de8fbec1d45918d095feb0089c2331d585d89af51d71"
SCOPE = dict(formal=False, formal_performance=False, throughput_claim=False,
             full_state_credit=False, numerical_gate_passed=False, diagnostic_only=True,
             formal_pairs=0, authorized_run=False, numerical_credit_for_fallback=False)


def checked(path):
    require(not path.is_symlink() and path.is_dir(), "expected real directory")
    return path.resolve(strict=True)


def code():
    raw = read(Path(p.__file__)).replace(b"\r\n",b"\n")
    require(digest(raw)==PROOF_CODE, "proof38 source drift")
    return raw.decode("utf-8")


def resident(owner, pids):
    """Reuse the pinned implementation privately, changing one allowed pair."""
    src = inspect.getsource(p.resident)
    old = '(role, mode) in (("candidate", "verify"), ("Bobs", "measure"))'
    require(code().count(src)==1 and src.count(old)==1, "resident checker drift")
    updated = src.replace(old,'(role, mode) == ("candidate", "measure")')
    local = dict(vars(p))
    exec(compile(updated, "<S38.measure41.resident>", "exec"),local)
    ranks = local["resident"](owner,pids,role="candidate",mode="measure")
    require(len(ranks)==4 and all(r["exact_roundtrips"]==173 for r in ranks),
            "missing resident proof")
    return ranks


def prior(work):
    """Rebuild the production site, HTTP, bounded verify, VTC and all workers."""
    code()
    site = checked(work/"site")
    base = work.parent
    parent = checked(base/"tw26c64")
    owner = checked(base.parent/VERIFY)
    report = site/"tw38-lv.json"
    archived = read(work/"tw38-lv-proof.json",PROOF)
    http = json.loads(read(report,HTTP))
    read(site/(VERIFY+".evidence"),EVIDENCE)
    with tempfile.TemporaryDirectory() as tmp:
        result = p.verify(parent,site,owner,report,site,Path(tmp))
    require((json.dumps(result,sort_keys=True,allow_nan=False)+"\n").encode()==archived
            and result["owner"]==VERIFY and result["evidence_sha256"]==EVIDENCE
            and result["http_exit"]==int(read(site/"tw38-lv-http-exit"))==2
            and result["actual_input_checks"]==result["boundary_checks"]==4*189*269
            and result["eligible_steps"]==269 and result["exact_roundtrips"]==692
            and result["verified_calls"]==result["direct_calls"]==53952
            and result["exact_streams"]==7 and result["measured_exact"]==5
            and http["manifest_sha256"]==EVIDENCE and http["plugin_hashes"]==p.SITE,
            "prior verification mismatch")
    link = {k:http[k] for k in ("owner","manifest_sha256","exact_streams",
                               "measured_exact","plugin_hashes")}
    return dict(verification=link, proof_sha256=PROOF, report_sha256=HTTP,
                verified_steps=result["eligible_steps"], verified_calls=result["verified_calls"],
                verification_http_exit=result["http_exit"], verification_free_http_exact=False,
                manifest_sha256=p.MANIFEST, **SCOPE)


def launch(owner, link):
    """No extra observer, ordered transport or profile. Full argv is re-rendered in replay."""
    root = checked(owner/"candidate")
    raw = read(root/"ENTRY_PLAN.json")
    plan = json.loads(raw)
    native = json.loads(read(owner.parent/p.q64.qa.BASELINE/"native"/"ENTRY_PLAN.json"))
    plugins = native["plugins"]+",q38_weave"
    env = dict(PYTHONPATH=str(root/"site"),VLLM_PLUGINS=plugins,
               Q38_WEAVE_MODE="measure",Q38_WEAVE_DIR=str(root/"q38_weave"))
    spec = dict(plugins=[dict(key="q38_weave",module="tw_live",files=list(p.SITE),
                              env=dict(Q38_WEAVE_DIR="$TRACE",Q38_WEAVE_MODE="measure"))])
    require(native["arm"]=="A" and native["profiling"] is False
            and plan["arm"]=="B" and plan["profiling"] is False and plan["simultaneous"] is True
            and plan["formal_comparison"] is False and plan["plugins"]==plugins
            and plan["base_env_sha"]==native["base_env_sha"]
            and plan["plugin_env"]==env and plan["spec"]==spec
            and plan["plugin_hashes"]==p.SITE and plan["verification"]==link
            and plan["launcher_sha"]==p.q64.LIVE and plan["auditor_sha"]==p.q64.AUDIT
            and not any(x.exists() or x.is_symlink() for x in
                        (owner/"Aobs",owner/"Bobs",root/"q38_observe",root/"Q64_VERIFY_BUDGET.json")),
            "unexpected observer, profiling, prior, or measurement launch")
    return digest(raw)


def replay(work, owner, link, lists, report=None):
    """Use only the original site audit subcommand. It compares all files and SSE."""
    site,base = work/"site",work.parent
    entry = site/"q64_live.py"
    read(entry,p.q64.LIVE)
    read(site/"q64_audit.py",p.q64.AUDIT)
    read(lists/(VERIFY+".evidence"),EVIDENCE)
    listing = digest(read(lists/(owner.name+".evidence")))
    cmd = [sys.executable,"-B",str(entry),"audit","--mode","measure",
           "--helpers",str(base/"pressure02"),
           "--frozen",str(base/"natural-q64.QArrOr70"/"private"/"frozen.json"),
           "--lists",str(lists),"--verified",str(base.parent/VERIFY),"--owner",str(owner)]
    proc = subprocess.run(cmd,cwd=site,stdout=subprocess.PIPE)
    payload = proc.stdout
    require(proc.returncode in (0,2) and (report is None or read(report)==payload),
            "HTTP re-audit failure or supplied report drift")
    http = json.loads(payload)
    require(http["manifest_sha256"]==listing and http["owner"]==owner.name
            and http["mode"]=="measure" and http["verification"]==link
            and http["plugin_hashes"]==p.SITE and http["formal_comparison"] is False
            and http["diagnostic_only"] is True and http["workers"]["first_hit_only"] is True
            and http["workers"]["observed_steps_per_rank"]==1
            and (proc.returncode==0)==(http["exact_streams"]==34),
            "incorrect measured receipt")
    return payload,proc.returncode


def workers(owner, detail):
    """Cross-bind projection, VTC and loading receipts independently by rank."""
    root = owner/"candidate"/"q38_weave"
    pids = detail["pids"]
    ranks = resident(owner,pids)
    for i,worker in enumerate(ranks):
        for vtc in (False,True):
            name = f"vtc22-{i}.jsonl" if vtc else f"rank-{i}.jsonl"
            path = root/"vtc22"/name if vtc else root/name
            pin = detail["sha256" if vtc else "projection_worker_sha256"][name]
            head = json.loads(read(path,pin).splitlines()[0])
            require(all(type(head[k]) is int and head[k]==worker[k]
                        for k in ("pid","rank","physical"))
                    and (head["mode"]=="measure" if vtc else head["verify"] is False),
                    "worker identity mismatch")
    return ranks


def review(work, owner, binding, payload, status, out):
    """The first projection hit and inferred eligibility have separate fields."""
    site = work/"site"
    http = json.loads(payload)
    report = out/"http.json"
    with report.open("xb") as f:
        f.write(payload)
    projected = p.projection(owner,report)
    projection = p.emit(out,"projection",projected)
    direct = subprocess.check_output([sys.executable,"-B",str(site/"vtc22_audit.py"),
                                     str(owner),str(projection)],cwd=site)
    vtc = out/"vtc.json"
    with vtc.open("xb") as f:
        f.write(direct)
    layout = work.parent/"tw22stack64"/"tw22-sv64-layout.json"
    detail = p.coverage(owner,report,vtc,layout)
    cov = p.emit(out,"coverage",detail)
    require(detail["mode"]=="measure" and detail["verification_owner"]==binding["verification"]["owner"]
            and detail["projection"]==projected and detail["source_sha256"]==p.LONG
            and detail["verified_calls"]==0 and detail["direct_calls"]>0
            and detail["selector_eligible_steps_per_rank"]==1 and projected["structural_hits_per_rank"]==63
            and projected["actual_input_checks"]==projected["boundary_checks"]==0
            and projected["true_same_input_check"] is False and projected["pins"]==p.SITE
            and projected["report_sha256"]==digest(payload) and projected["eligible_steps"]>=1,
            "invalid projection or VTC coverage")
    ranks = workers(owner,detail)
    p.emit(out,"resident",ranks)
    complete = not (detail["unverified_projection_rows"] or detail["unverified_vtc_shapes"]
                    or detail["unverified_vtc_shape_layer_count"])
    require(detail["prior_shape_coverage_complete"] is complete,"coverage verdict drift")
    result = dict(owner=owner.name, prior=binding, manifest_sha256=p.MANIFEST,
                  stage_evidence_sha256=http["manifest_sha256"], report_sha256=digest(payload),
                  coverage_sha256=digest(read(cov)), ranks=ranks, exact_roundtrips=692,
                  free_http_exit=status, free_http_exact=status==0, measured_exact=http["measured_exact"],
                  exact_streams=http["exact_streams"], first_differences=http["first_differences"],
                  prior_shape_coverage_complete=complete,
                  uncovered_projection_rows=detail["unverified_projection_rows"],
                  uncovered_vtc_shape_layers=detail["unverified_vtc_shape_layer_count"],
                  projection_observed_steps_per_rank=1, projection_observed_layers_per_rank=63,
                  projection_eligible_steps_from_engine=projected["eligible_steps"],
                  all_projection_steps_observed=False, measured_boundary_checks=0,
                  vtc_direct_calls=detail["direct_calls"], vtc_verified_calls=0,
                  guard_bypass_steps=detail["guard_bypass_steps"], observer=False,profiling=False,
                  audit_exit=0 if status==0 and complete else 2, **SCOPE)
    return result


def audit(work, owner, lists, report, out):
    require(owner.parent==work.parent.parent and owner.name not in (VERIFY,p.q64.qa.BASELINE),
            "unexpected measure owner")
    binding = prior(work)
    link = binding["verification"]
    entry_sha = launch(owner,link)
    payload,status = replay(work,owner,link,lists,report)
    result = review(work,owner,binding,payload,status,out)
    require(launch(owner,link)==entry_sha,"entry changed during audit")
    return dict(result,entry_sha256=entry_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action",required=True)
    for action in ("prior","audit"):
        sub = commands.add_parser(action)
        sub.add_argument("work",type=Path)
    sub.add_argument("owner",type=Path)
    for name in ("lists","report","reports"):
        sub.add_argument("--"+name,type=Path)
    args = parser.parse_args()
    work = checked(args.work)
    if args.action=="prior":
        result = prior(work)
        result["audit_exit"] = result["verification_http_exit"]
    else:
        owner = checked(args.owner)
        lists = checked(args.lists or work/"site")
        if args.reports:
            out = args.reports.resolve()
            require(not args.reports.is_symlink() and all(x not in out.parents for x in
                    (owner,work/"site",work.parent/"tw26c64",owner.parent/VERIFY,
                     owner.parent/p.q64.qa.BASELINE)), "unsafe reports directory")
            out.mkdir(mode=0o700)
            result = audit(work,owner,lists,args.report,out)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                result = audit(work,owner,lists,args.report,Path(tmp))
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    raise SystemExit(result["audit_exit"])


if __name__=="__main__":
    main()

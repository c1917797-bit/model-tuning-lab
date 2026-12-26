"""Reproduce the two independent native controls before timing the unchanged release."""
from pathlib import Path
import subprocess as sp
import sys

import probe199 as probe
import plan160 as plan
import client160
from plan160 import score, check, digest, read, save

HERE=Path(__file__).resolve().parent
ROOT="e2e-48h-20261226T102424Z.2xVT5rEr"
PIN="d4fe61fde200d7cffce94b9e8bf6647ccdde6ee018e4bf3107f1825a25c3b076"
SOURCES={
    32:("cac9a5211bd6fabd7446956d5590078abe1a8962c787596c8052877cd3374aa5",
        "eab34448e226e064822b0f138bf643307a96a1dc41927a00bb1b251123e5b507",
        "681282a276c03643849ad087264825f19effd57481c4725613b48d3ee9449299",
        "tw201-control.NOY5I3wM",
        "ec4e080fef2d5f890fad4135b2d3ef3d12cdb47a467f9ea713d246280e3f0abf",
        "72480830d1e474bedec312d8cddc3bad7490009af51f04a4c90db923a3fb2d17"),
    64:("0adb0eb28835227085de7e331417572aafd35be02eef33681a7e641945653761",
        "7bbe0e29ef4737829beb78ea8855103ef1dbdb22d8bdd430eac513c13ec06847",
        "34a719e1ece80e03823141d2b674de96901b61324e671510239dbc5cad6ce49b",
        "tw201-control.kcEO583H",
        "87f41d7509ef85f644a0a1be969db36a7d9321005f9f129f22a75c9e13adac20",
        "5aa47fd52516b12bc64ca5269b10c2af1fa0309d106e368a850199b0c26f9e51"),
}


def audit(d,k,job,script,pin,report,expected):
    path=job/report
    check(job.resolve(strict=True)==job and path.resolve(strict=True)==path
          and digest(job/"launch.sha256")==pin and digest(path)==expected,"sealed inputs")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=job,check=True)
    data=sp.check_output([sys.executable,"-B",script,"audit",str(d),str(k),pin],
                         cwd=job,timeout=420)
    check(data==path.read_bytes() and digest(path)==expected,"audit differs")
    return read(path)


def exact(row,c):
    return (row["response_control_exact"] is True and row["matched_tokens"]==32*512
            and row["release_vs_control"]==row["same_packet_widths"]==32
            and row["same_geometry"] and row["same_observed_order"]
            and row["step_counts"][1]==row["step_counts"][2]>0
            and row["first_change_records_equal"]
            and row["full_changed_streams_reproduced"]==row["changed"]
            and row["native_vs_control"]==row["native_vs_release"]==32-row["changed"]
            and c["all_ids_equal"] and c["same_packet_widths"] and c["same_frames"]
            and c["order"]["verified_native_enqueues"]==34
            and c["order"]["measured_waves"]==[32]
            and c["order"]["complete_single_wave"] and c["order"]["all_queued_in_dispatch_order"])


def validate(k,common,b,c,m,n):
    p=b["proof"]
    check(b["wheel"]==m["wheel"]==probe.deploy.WHEEL and b["common"]==m["common"]==common
          and b["profile"]==m["profile"]==k and b["peak"]==m["B"]["peak_http"]==32
          and len(set([b["owner"],c["owner"],m["owner"],n["owner"],b["native"]]))==5
          and b["native"]==m["A"]["owner"],"independent runs")
    check(len(set(p["pids"]))==4 and p["direct_calls"]>0 and m["B"]["direct_calls"]>0
          and p["input_checks"]==p["output_checks"]==756*len(p["projection_rows"])>0
          and p["resident"]==m["B"]["resident_roundtrips"]==(692 if k==64 else 0)
          and b["coverage"]["direct_exercised"] and p["mixed_events"]>0,"numerical coverage")
    check(exact(m["proof"],c) and exact(n["three"],n)
          and c["source"]==m["proof"]["free"]==probe.PRIOR[k][2]
          and n["source"]==SOURCES[k][2],"independent native replay")
    return dict(verify=m["proof"],measure=n["three"],workers=p,
                owners=[x["owner"] for x in (b,c,m,n)],free_exact=m["measured_exact"],
                common=common,profile=k,free_lossless=False,worker_state_proven=False,
                timing_only=True,prior=probe.PRIOR[k],receipts=SOURCES[k])


def qualify(d,k):
    check(HERE.parent.name==ROOT,"scope")
    base=d.parent.parent/probe.OLD
    b,c,h,j=probe.PRIOR[k]
    u,v,w,ctrl,x,y=SOURCES[k]
    old=f"result-{k}.json"
    new=f"audit{k}.json"
    jobs=[(base/b,"long174.py",u,old,h),(base/c,"native176.py",v,old,j),
          (HERE.parent/"tw199-probe.ixvzp73T","probe199.py",PIN,new,w),
          (HERE.parent/ctrl,"shadow201.py",x,new,y)]
    data=[audit(d,k,*job) for job in jobs]
    t=score.context(d,k)
    t.unified=True
    folder=d/"tw160-preflight.SNAKLqFd"
    common=probe.base.stage160.bound(t,folder)["common"]
    evidence=validate(k,common,*data)
    record=HERE/f"independent{k}.json"
    save(record,evidence)
    wire=t.wire
    file=HERE/f"proof{k}.json"
    save(file,dict(schema="qwen38.c32.candidate-qualification/v1",
                   actual_candidate_checks_passed=True,scope="native matched long-run timing only",
                   model_id=wire.MODEL,revision=wire.REVISION,input_tokens=k*1024,
                   output_tokens=512,offered_concurrency=32,physical_npu=[2,3,4,5],
                   inputs_sha256=digest(plan.input_path(t)),
                   runtime_identity_sha256=digest(folder/str(k)/"runtime.json"),
                   candidate_source=wire.ref3(probe.deploy.wheel(t)),
                   independent_evidence=wire.ref3(record)))
    p=client160.qualification(t,folder,file,digest(file))
    print(k,digest(file),digest(record),[s["key"] for s in p["slots"]],flush=True)


if __name__=="__main__":
    qualify(Path(sys.argv[1]),int(sys.argv[2]))

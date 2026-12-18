"""Instrument the user's standalone evaluator without changing the scored invocation."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

base = Path(__file__).resolve().parent
run = base.parent
cases = (1024, 4096, 16384, 65536, 1048576)
metrics = {
    "task_us": "Task Duration(us)", "core_us": "aicore_time(us)",
    "vec_us": "vec_time(us)", "scalar_us": "scalar_time(us)",
    "mte2_us": "mte2_time(us)", "mte3_us": "mte3_time(us)",
    "vec_ratio": "vec_ratio", "scalar_ratio": "scalar_ratio", "mte2_ratio": "mte2_ratio",
    "mte3_ratio": "mte3_ratio", "cycles": "total_cycles", "icache_miss_rate": "icache_miss_rate"
}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def validate_inputs():
    for k,v in PINS.items():
        if sha(base/k) != v:
            raise RuntimeError("Pinned evaluation input changed: "+k)

def summarize(folder, log):
    ops = list(folder.rglob("op_summary*.csv"))
    if len(ops) != 1:
        raise ValueError(f"{len(ops)} op_summary CSVs")
    csv_path = ops[0]
    with csv_path.open(encoding="utf-8-sig",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["OP Type"].strip()=="AddExample" and r["Task Type"].strip()=="AI_CORE"]
    if len(rows) != len(cases)*23 or any(r["Device_id"].strip()!="0" for r in rows):
        raise ValueError("Wrong number of AddExample device 0 tasks")
    validations=[]
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith('{"N":'):
            validations.append(json.loads(line))
    if [v["N"] for v in validations if v["passed"] and v["repeats"]==20]!=list(cases):
        raise ValueError("Profiled application did not pass all CPU comparisons")
    output=[]
    for n in cases:
        key=f"{n},1,1,1"
        tasks=[r for r in rows if r["Output Shapes"].strip('" ') == key]
        if len(tasks)!=23 or len({r["Block Num"] for r in tasks})!=1:
            raise ValueError(f"Bad shape or inconsistent block count: {n}")
        if any(r["Input Shapes"].strip('" ') != key+";"+key or r['Output Data Types'].strip()!='FLOAT' for r in tasks):
            raise ValueError("Wrong input shape or dtype")
        if any(float(a["Task Start Time(us)"])>float(b["Task Start Time(us)"]) for a,b in zip(tasks,tasks[1:])):
            raise ValueError("Profile timestamps out of order")
        values={}
        for name,col in metrics.items():
            series=[float(r[col]) for r in tasks[3:]]
            if not all(math.isfinite(x) and x>=0 for x in series):
                raise ValueError(f"Invalid {col}")
            values[name]=round(statistics.median(series),6)
        if min(values[m] for m in ['task_us','core_us','cycles','mte2_us','mte3_us'])<=0:
            raise ValueError("Invalid task metrics")
        output.append(dict(N=n,blocks=int(tasks[0]["Block Num"]),samples=20,warmup_omitted=3,**values))
    return dict(device=0,group="PipeUtilization",operator="AddExample",cpu_checks=5,
                source_csv=str(csv_path.relative_to(run)),csv_sha256=sha(csv_path),
                applied_statistic="median",cases=output)

def capture(report):
    cid=Path.cwd().name
    if not re.fullmatch("[a-f0-9]{32}",cid) or not report.stem.startswith(cid+"-"):
        raise ValueError("Unexpected report location")
    if not all(c["passed"] for c in json.loads(report.read_text())["cases"]):
        print("Skipping profiling of incorrect candidate",flush=True)
        return
    folder=run/"profiles"/report.stem
    folder.mkdir(mode=0o700)
    snap=run/"workflow/crc-campaign/snapshots"/cid/"examples/add_example"
    package=Path("/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer")
    tbe=package/"op_impl/ai_core/tbe"
    header=tbe/"custom_transformer_impl/ascendc/add_example/op_kernel/add_example.h"
    binaries=sorted((tbe/"kernel/ascend310p/add_example").glob("AddExample*.o"))
    installed=[header,package/"op_api/lib/libcust_opapi.so",*binaries]
    before={str(f.relative_to(package)):sha(f) for f in installed}
    if not binaries or sha(header)!=sha(snap/"op_kernel/add_example.h"):
        raise RuntimeError("Installed operator differs from the submitted kernel")
    report_hash=sha(report)
    for attempt in (1,2):
        data=folder/("capture-"+str(attempt))
        data.mkdir()
        log=data/"msprof.log"
        cmd=["msprof","--application="+str(base/"profile_runner"),"--output="+str(data),
             "--task-time=on","--aic-mode=task-based","--aic-metrics=PipeUtilization"]
        try:
            with log.open("wb") as stream:
                subprocess.run(cmd,check=True,stdout=stream,stderr=subprocess.STDOUT,timeout=210,cwd=data,
                                env=dict(os.environ,ASCEND_VISIBLE_DEVICES="0"))
            result=summarize(data,log)
            break
        except (ValueError, KeyError, subprocess.SubprocessError) as err:
            print("msprof attempt",attempt,"failed:",str(err)[:160],flush=True)
            if attempt==2:
                raise
            time.sleep(3)
    if sha(report)!=report_hash or before!={str(f.relative_to(package)):sha(f) for f in installed}:
        raise RuntimeError("Operator or scored report changed during capture")
    result.update(report=report.name,report_sha256=report_hash,candidate_id=cid,
                  installed_sha256=before,command=cmd,profile_application_sha256=sha(base/"profile_runner"))
    temp=folder/"summary.tmp"
    temp.write_text(json.dumps(result,indent=2)+"\n")
    temp.replace(folder/"summary.json")
    print("Validated separate PipeUtilization capture",report.name,result['csv_sha256'],flush=True)

PINS = {'profile_runner': '3b02c6f3a845c77db84ae8702dd39c36d7d955771dc84cbc2096f0d7508b4d6d', 'profile_runner.cpp': '19a41ad7227b4a04a2cd7af77ce9ea0111321d12a53b8514b14cf4198c4fa21e', 'runner_add_example.cpp': '46ebdf7ed089930747cd9701a77b491d42d90c16f2cfdf45bfe8b2a25a7942ac', 'evaluate_add.py': '9697eab063bb010708cee45c84a53647fd3db1168ec12d1435c31acd87d258f1'}

if __name__=="__main__":
    validate_inputs()
    env=dict(os.environ,ASCEND_VISIBLE_DEVICES="0",PYTHONDONTWRITEBYTECODE="1")
    if sys.argv[1]=="build":
        print(subprocess.check_output(["df","-h","/"],text=True),flush=True)
    subprocess.run([sys.executable,str(base/"evaluate_add.py"),*sys.argv[1:]],check=True,env=env)
    if sys.argv[1]=="evaluate":
        capture(Path(sys.argv[sys.argv.index("--report")+1]))


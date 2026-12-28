"""One independent native witness per stable candidate group.

The native diagnostic uses the frozen generic tw_wave sorter, with no table,
candidate wheel, block override, history, answer or candidate request order in
the service. Only the closed audit process opens the stream to compare IDs.
"""
import json
import os
import re
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
B=ROOT/"stable367"
PIN="aabfbedd488fbb3da6a2b7579cafad49a0278c3b8cfbf4cfb56d95a4714dee4d"
sys.path.insert(0,str(B))
import stable366 as job
from stable366 import base, require, digest


def label(k,pin):
    require(k in (32,64),"profile")
    return f"tw-content368-q{k}-"+pin[:9]


def scope(pin):
    require(HERE==ROOT/"content368" and digest(HERE/"launch.sha256")==pin,"binding")
    sp.run(["sha256sum","-c","--quiet","launch.sha256"],cwd=HERE,check=True)
    require(digest(B/"stable366.py")=="0f0e96e7b347b440e8ad4f924cbf06a88308f6bcf79ac7a6dd58b9b5ac4b9f40"
            and digest(B/"sequence366.py")=="04c65dc90d54f70645ad8912336c0038969633c670438795481c289bf7b9ac3d","reader")
    return job.bind(PIN)


def prior(r,k):
    rows=[]
    for i in (1,2):
        f=B/f"q{k}-b{i}.json"
        rec=r.read(f)
        require(rec==r.read(B/f"q{k}-b{i}.readback") and rec["profile"]==k and
                rec["wheel"]==job.SHA and rec["owner"].startswith(job.label(k,i,PIN)+".")
                and rec["full_admission"] and rec["http_matches_expected"],"candidate evidence")
        rows.append(rec)
    require(rows[0]["owner"]!=rows[1]["owner"] and
            all(rows[1]["self"][name] for name in ("all_ids_equal","same_packet_widths","same_frames")),
            "no stable pair")
    return rows


def make(r,k):
    import stage160
    t=r.n.score.context(r.q.D,k)
    plan=stage160.bound(t,r.q.PLAN)
    require(stage160.requests(t)==plan["request"]["request_hashes"],"input drift")
    keys=list(map(r.n.tw_wave.content,t.prompts))
    ranks=keys[:2]+sorted(keys[2:])
    require(len(set(ranks))==34,"distinct content")
    src=(plan["request"]["inputs"]["sha256"],ranks,924 if k==64 else None,None,None)
    return t,plan,src


def run(r,w,stamp,k,pin,action):
    import positions176
    n=r.n
    name=label(k,pin)
    t,plan,src=make(r,k)
    path=Path.cwd()/"tw_wave.py"
    require(digest(path)==n.natural22.PINS["tw_wave.py"],"generic API")
    def package(_):
        return {"tw_wave.py":path.read_bytes(),
                "q38_wave-0.1.dist-info/METADATA":b"Metadata-Version: 2.1\nName: q38-wave\nVersion: 0.1\n",
                "q38_wave-0.1.dist-info/entry_points.txt":b"[vllm.general_plugins]\nq38_wave = tw_wave:register\n"}
    options=dict(HERE=HERE,label=lambda _:name,package=package)
    if k==64:
        options.update(entry=r.p.entry,capacity=r.p.capacity)
    with patch.multiple(n,**options):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"native"
            out.mkdir()
            spec,env=n.entry(t,plan,out,12345,pin,stamp,src,True)
            require(n.OPTION not in spec["argv"] and "q38_weave" not in env["VLLM_PLUGINS"]
                    and spec["plugins"]["tw_wave.py"]==digest(path),"no table or cache override")
        if action=="plan":
            return dict(profile=k,source=src[0],order=spec["order_hash"],generic=digest(path))
        if action=="run":
            owner=t.h.owner_dir()
            require(owner.parent==ROOT and owner.name.startswith(name+".") and not (owner/"native").exists(),"unique owner")
            base.remaining(r,w,ROOT,"run")
            n.serve(t,plan,pin,stamp,src)
            return dict(owner=owner.name,formal=False)
        require(action=="audit","action")
        trace=base.terminal(r,ROOT,name,w)
        rows=prior(r,k)
        packets=[]
        for rec in rows:
            root=ROOT/rec["owner"]/"candidate"
            require(root.parent.parent==ROOT and r.q.runner.tree(root)==rec["tree"],"candidate tree")
            packets.append(n.order174.packets(root,k,rec["client"]))
        old,_=n.score.historical(t,"A")
        audit=n.audit(t,plan,pin,stamp,(*src[:3],packets[0],dict(native=old["owner"])))
    ctrl=ROOT/audit["owner"]/"native"
    data=n.order174.packets(ctrl,k,audit["client"])
    require((ctrl/"site/tw_wave.py").read_bytes()==path.read_bytes() and
            audit["order"]["verified_native_enqueues"]==34 and
            audit["order"]["complete_single_wave"] and audit["order"]["all_queued_in_dispatch_order"],"admission")
    metrics=[]
    for blob in packets:
        val=n.outcome(data,blob)
        val["same_http_order"]=val["comparison"]["same_http_rank"]==32
        val["same_inputs_and_outputs"]=val["all_ids_equal"]
        val["same_order_exact"]=all(val[key] for key in ("same_http_order","same_packet_widths","same_frames","all_ids_equal"))
        val["matching_ids"]=sum(x==y for key in t.h.KEYS[2:]
              for x,y in zip(blob["rows"][key]["ids"],data["rows"][key]["ids"],strict=True))
        val["changes"]=positions176.changes(data,blob)["changes"]
        metrics.append(val)
    result=dict(profile=k,scheduler=trace,native_owner=audit["owner"],manifest=audit["manifest"],
                blocks=audit["blocks"],verified=audit["order"]["verified_native_enqueues"],formal=False,
                compared_to_b=metrics,free=False)
    dst=HERE/f"c{k}.json"
    if dst.exists():
        require(r.read(dst)==result,"drift")
    else:
        r.q.save(dst,result)
    return result


def launch(r,w,k,pin):
    prior(r,k)
    state=r.q.D.parent/".main-state"
    name=label(k,pin)
    require(not list(ROOT.glob(name+".*")) and not list(state.glob("tp4-"+name+".*")),"no reissue")
    cmd=[sys.executable,"-B",str(Path(__file__).resolve())]
    count=0
    while True:
        base.remaining(r,w,ROOT,"wait")
        if (state/"tp4.json").exists():
            time.sleep(10)
            continue
        info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
            time.sleep(7)
            continue
        scope(pin)
        base.remaining(r,w,ROOT,"wait")
        output=HERE/f"c{k}.{count}.log"
        with output.open("x") as f:
            status=sp.run([sys.executable,"-B",str(r.q.MAIN),"--config",str(ROOT/"YYP_LEASE_CONFIG.json"),
                          "--wait-seconds","60","tp4",name,"--","timeout","-k","95s","2540s",
                          *cmd,"run",str(k),pin],stdout=f,stderr=sp.STDOUT).returncode
        trace=base.receipt(output,state,name)
        action=base.disposition(status,len(list(ROOT.glob(name+".*"))),(trace/"admission.json").is_file())
        if action=="audit":
            break
        require(r.read(trace/"admission_denied.json")["status"]==75,"uncertain")
        count+=1
        time.sleep(16)
    return json.loads(sp.check_output([*cmd,"audit",str(k),pin],timeout=420))


if __name__=="__main__":
    os.umask(0o077)
    act,profile,pin=sys.argv[1:]
    r,w,stamp=scope(pin)
    k=int(profile)
    print(json.dumps(launch(r,w,k,pin) if act=="dispatch" else run(r,w,stamp,k,pin,act),
                     sort_keys=True,allow_nan=False))

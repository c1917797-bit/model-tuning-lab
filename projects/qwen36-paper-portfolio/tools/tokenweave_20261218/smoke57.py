"""Run one arm of the original C32 quality smoke with the S38 deployment.

Use only via MAIN. Both arms use the unmodified Q64 stack and released MTP1.
The archived six score-bearing tasks and all other 26 requests stay on yyp.
No generated code is run here. Timing is not a performance observation.
"""
import json
import os
import signal
import sys
import time
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS


FROZEN = "73b15ce2b9ecc79ee3509608b4f7a4f6728df05c94a115617bea55f8e7462d05"
A = "4112c3594c9f31dcc2102e99402e7721666a776c8a852ebc1f653056f537ab51"
B = "00ae6421e5268e0a35dad572fb94927eef29afb7f9ac9ea65b49deff7effb09b"
READY = "09ff62a1135be4246664732e143c594c93e48d1d66d036b4a2422d43e828fd31"
MEASURE = "2da75282ff6683b0e1eb5d1d29ad7ca14e46cd24a9b44ae13d2786a341070ea0"
AUDIT = "ddaafb225d31611e73d19bccca6d5feb34279bd87a9b8135042f0775f6133b33"
ROLES = {"A":"native", "B":"candidate"}
SCORED = ("GSM8K","HumanEval","MMLU")


def need(test, msg):
    if not test:
        raise ValueError(msg)


def pin(path, digest):
    need(path.is_file() and not path.is_symlink() and path.resolve() == path, path.name)
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == digest, "changed " + path.name)
    return raw


def waves(d):
    u = d.parent.parent / "qwen38-v030-quality-full-ready.ERGCUUjW"
    c = u / "native-mtp1-xdy1-quality-smoke.EM9ClHD8"
    k = u / "native-short-c32-calibration.2DmgjIX3"
    pins = {
        c/"quality_smoke_first_wave.py":"391ab0fdd515ebfc078ae181a2698845d8ca425ed9f9e069a4f745167d0a5ca4",
        k/"native_short_quality_c32.py":"3bea549e32861108351dc1f12dacd09d649527d32724ae62abbb61f27502608a",
        u/"full_quality_owner.py":"87039fbaab532fd68a0fdadddf9a711d04cb467c1c1a47b95235850a65b39a92",
        u/"readback_full_quality.py":"e3d3ada5adea6c74be596fe68e016d4ef956017173eba7c7cb3f17440d23f402",
        u/"prepare_full_quality.py":"bd918594623e74b15ff71ee8d73dad6376d80f8748cd40c43e36e5d7ac2b4012",
        u/"FULL_QUALITY_READY.json":READY,
    }
    for path, digest in pins.items():
        pin(path,digest)
    sys.path[:0] = [str(c), str(k), str(u)]
    import quality_smoke_first_wave as f
    need(Path(f.__file__) == c/"quality_smoke_first_wave.py"
         and Path(f.native.__file__) == k/"native_short_quality_c32.py", "quality readers")
    plan, wire, batch = f.first_wave()
    need(len(batch)==1 and len(batch[0])==32 and plan["probes"][0]["request_index_sha256"]==FROZEN,
         "wrong wave")
    items = [i for i,_ in batch[0]]
    need(len({i["ordinal"] for i in items})==32 and sum(i["prompt_tokens"] for i in items)==10940
         and sum(i["score_frozen_smoke"] for i in items)==6 and
         all(sum(i["score_frozen_smoke"] and i["task"]==task for i in items)==2
             for task in SCORED), "sample set")
    for item,body in batch[0]:
        check_body(item,body)
    return f,wire,batch


def check_body(item,body):
    need(body["model"]=="qwen38-27b" and body["max_tokens"]==2048 and body["ignore_eos"] is False
         and body["temperature"]==body["seed"]==0 and body["n"]==body["top_p"]==1
         and body["return_token_ids"] is True and body["stream"] is False
         and len(body["prompt"])==item["prompt_tokens"], "request contract")


def check_perf(x,v):
    need(x["owner"]==v["owner"]=="tw53-m1.wDAnx3gO" and v["report_sha256"]==MEASURE
         and x["diagnostic_only"] and not v["formal"] and v["audit_exit"]==2
         and x["measured_exact"]==v["measured_exact"]==5 and v["prior_shape_coverage_complete"]
         and v["exact_roundtrips"]==692 and not v["profiling"] and not v["observer"],
         "S38 diagnostic evidence")
    a,b = x["A"], x["B"]
    for row in (a,b):
        need(abs(row["wall_s"]*row["output_tok_s"]-16384)<1.e-6 and row["peak_http_inflight"]==32
             and row["geometry"]["context_rows"]==2097152, "speed workload")
    need(b["output_tok_s"]>=a["output_tok_s"]*1.15, "accuracy trigger")


def setup(d):
    timing = d/"tw53-timing.IG1UuPCn"
    x = json.loads(pin(timing/"http.json", MEASURE))
    v = json.loads(pin(timing/"verdict.json", AUDIT))
    check_perf(x,v)
    site = d/"tw38-oracle.PYEzbwtI"/"site"
    pin(site/"q64_live.py","c3eee4577cc272ca7d73d13637fb1a01c12f89930b204293e3ea6611b3d3a9d8")
    pin(site/"q64_audit.py","6dc3816af77b09a9f1fd21a724e68e11c7f5b65450fa159c93bb6a7cf15bd303")
    sys.path.insert(0,str(site))
    import q64_live as q
    need(q.HERE==site and Path(q.audit.__file__)==site/"q64_audit.py", "unexpected site")
    ctx=q.setup(d/"pressure02",d/"natural-q64.QArrOr70"/"private"/"frozen.json")
    old_a=json.loads(pin(d.parent/q.audit.BASELINE/"native"/"ENTRY_PLAN.json",A))
    old_b=json.loads(pin(d.parent/x["owner"]/"candidate"/"ENTRY_PLAN.json",B))
    need(ctx.scope==d.parent and q.sha_env(ctx.env)==ctx.env_sha==old_a["base_env_sha"]
         and old_b["plugin_hashes"]==x["plugin_hashes"] and old_b["spec"]==q.plugin("measure"),
         "deployment drift")
    plan,files=q.expected(ctx,d.parent/x["owner"]/"candidate","measure",old_b["port"],old_b["verification"])
    need(old_b==plan and q.common(ctx,old_a["port"])["argv"]==old_a["argv"],"reconstructed launch")
    f,wire,batch=waves(d)
    need(ctx.h.ALIAS=="qwen38-27b", "alias")
    return NS(q=q,ctx=ctx,h=ctx.h,f=f,wire=wire,batch=batch,old=old_b)


def make(t,arm,root,port):
    common=t.q.common(t.ctx,port)
    additions,files={},{}
    if arm=="B":
        plan,files=t.q.expected(t.ctx,root,"measure",port,t.old["verification"])
        need(common["argv"]==plan["argv"] and plan["plugin_hashes"]==t.old["plugin_hashes"],
             "unmatched B")
        additions=plan["plugin_env"]
    else:
        need(arm=="A","arm")
    args=common["argv"]
    need(args==t.ctx.cap.command(t.h,t.ctx.original,port,8064), "common command")
    return dict(arm=arm,argv=args,port=port,base_env_sha=t.ctx.env_sha,plugin_env=additions,
                plugin_hashes=t.old["plugin_hashes"] if additions else {},
                wave=FROZEN,quality=READY,original_a=A,original_b=B,performance=MEASURE,
                common_window=common["window_sha"],formal=False,profiling=False),files


def run(t,arm):
    h=t.h
    owner=h.owner_dir()
    need(owner.parent==t.ctx.scope,"owner")
    root=owner/ROLES[arm]
    root.mkdir(mode=0o700)
    port=h.open_port()
    plan,files=make(t,arm,root,port)
    env=dict(t.ctx.env)
    if arm=="B":
        more,pins=t.ctx.mp.stage(h,root,t.old["spec"])
        need((more,pins)==(plan["plugin_env"],plan["plugin_hashes"]),"B staging")
        t.q.check_site(root,files)
        env.update(more)
    else:
        need(not (root/"site").exists() and "PYTHONPATH" not in env and env["VLLM_PLUGINS"]==h.BASE,"native A")
    entry=root/"ENTRY_PLAN.json"
    h.write(entry,plan)
    link=t.f.ref(entry)
    service=None
    def abort(*_):
        raise SystemExit(124)
    old=signal.signal(signal.SIGTERM,abort)
    try:
        until=time.monotonic()+1260
        service=h.start(plan["argv"],env,root)
        pid=service.pid
        def start_ticks():
            return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19])
        birth=start_ticks()
        h.write(root/"pid.json",dict(pid=pid,start_ticks=birth))
        url=f"http://127.0.0.1:{port}"
        h.ready(service,url)
        need(service.poll() is None and birth==start_ticks(), "owner readiness")
        print("ready",arm,flush=True)
        os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
        refs=t.f.native.run_waves(t.wire,t.batch,url+"/v1/completions",root,link,until)
        need(service.poll() is None and start_ticks()==birth and len(refs)==1,"service identity")
        h.write(root/"completed.json",dict(wave=refs[0],entry=link,pid=pid,start_ticks=birth))
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        try:
            if service is not None:
                h.stop(service,root)
        finally:
            signal.signal(signal.SIGTERM,old)
    need(service.returncode==0,"server cleanup")


def reopen(t,arm,owner):
    need(owner==owner.resolve(strict=True) and owner.parent==t.ctx.scope, "scope")
    t.q.audit.closed(owner)
    root=owner/ROLES[arm]
    path=root/"ENTRY_PLAN.json"
    plan=t.q.read(path)
    expected,files=make(t,arm,root,plan["port"])
    need(plan==expected, "plan mismatch")
    if arm=="B":
        t.q.check_site(root,files)
    else:
        need(not any((root/name).exists() for name in ("site","q38_resident38","q38_weave")), "native site")
    completed=t.q.read(root/"completed.json")
    pid=t.q.read(root/"pid.json")
    need(completed["entry"]==t.f.ref(path) and pid=={k:completed[k] for k in pid}
         and t.q.read(root/"cleanup.json")==dict(pid=pid["pid"],server_exit=0), "invalid cleanup")
    stats=t.f.native.verify_wave(t.wire,completed["wave"],root,1,t.batch[0],completed["entry"])
    need(stats["requests"]==32 and len(stats["cases"])==32 and stats["peak_client_inflight"]==32,
         "incomplete C32")
    data=t.f.objects(completed["wave"],root/"wave-01","WAVE_END.json")
    return plan,stats,data["records"]


if __name__=="__main__":
    action,base=sys.argv[1:3]
    t=setup(Path(base).resolve(strict=True))
    if action=="plan":
        left=make(t,"A",Path("/plan/native"),1)[0]
        right=make(t,"B",Path("/plan/candidate"),1)[0]
        need(left["argv"]==right["argv"] and left["base_env_sha"]==right["base_env_sha"],"unmatched")
        print(json.dumps(dict(wave=FROZEN,rows=32,score_cases=6,plugins=right["plugin_hashes"],
                              perf=MEASURE,base_env=left["base_env_sha"],formal=False),sort_keys=True))
    elif action=="run":
        run(t,sys.argv[3])
    elif action=="audit":
        arm=sys.argv[3]
        plan,stats,_=reopen(t,arm,Path(sys.argv[4]))
        print(json.dumps(dict(arm=arm,wave=FROZEN,output=stats["output_tokens"],count=stats["requests"],
                              inflight=stats["peak_client_inflight"],score_cases=6,formal=False),sort_keys=True))
    else:
        raise ValueError("action")

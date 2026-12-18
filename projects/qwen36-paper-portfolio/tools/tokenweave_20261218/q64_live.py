"""One Q64 TokenWeave candidate only, pinned to the successful native capacity run."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import SimpleNamespace

import q64_audit as audit
from q64_audit import check, digest, read

HERE = Path(__file__).resolve().parent
MP = "72a7e1d54dc00076aa1e3f2f1a02c0ee5e19c804942367c532de3c10165ccfca"
CAP = "bb59ac2d69953b766ba598706f0b8595eddafbdcb4d76b8481e91e210b6ffd7b"
FILES = ["tw_live.py", "tw_stream.py", "tw_capture.py"]


def load(path,pin):
    check(digest(path)==pin, "helper drift "+path.name)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plugin(mode):
    check(mode in ("verify","measure"),"mode")
    spec = read(HERE/(mode+".json"))
    check(spec=={"plugins":[dict(key="q38_weave",module="tw_live",files=FILES,
          env={"Q38_WEAVE_DIR":"$TRACE","Q38_WEAVE_MODE":mode})]}, "only the single TokenWeave plugin")
    return spec


def sha_env(env):
    return hashlib.sha256(json.dumps(env,sort_keys=True).encode()).hexdigest()


def common(ctx,port):
    h,cap = ctx.h,ctx.cap
    check(type(port) is int and 0<port<65536,"port")
    return dict(argv=cap.command(h,ctx.original,port,8064), pins=ctx.pins, port=port,
                formal_comparison=False, simultaneous=True, profiling=False, ceiling=8064,
                input_override=[32768,cap.LENGTH], window_sha=digest(ctx.scope/"window.json"),
                sse_line_max=ctx.wire.SSE_LINE_MAX, sse_file_max=ctx.wire.SSE_FILE_MAX,
                base_env_sha=ctx.env_sha)


def setup(helpers,frozen):
    src = HERE/"mp_run.py"
    if not src.is_file():
        src = HERE.parent/"mixed_q38_20261218"/"mp_run.py"
    mp = load(src,MP)
    # Private launcher namespace. stage() reads only the pinned single-plugin spec here.
    mp.HERE = HERE
    h,probe = mp.helpers(helpers)
    cap = load(helpers/"capacity_q64.py",CAP)
    check(cap.Q64==audit.FROZEN and (cap.LENGTH,cap.WIDTH,cap.OUTPUT)==(65536,32,512),"Q64")
    original,_ = h.inputs()
    prompts = cap.frozen(frozen)
    wire,verifier = probe.load_transport()
    cap.adapt(wire,verifier,h.ALIAS,prompts)
    env = h.environment()
    check(env["VLLM_PLUGINS"]==h.BASE and "PYTHONPATH" not in env and
          env["HCCL_DETERMINISTIC"]=="true", "base environment")
    scope = h.LEGACY.parents[2].resolve(strict=True)
    owner = scope/audit.BASELINE
    listing = helpers/(audit.BASELINE+".evidence")
    check(digest(listing)==audit.A_LIST and digest(helpers/"capacity_checked.json")==audit.A_REPORT
          and digest(helpers/"stepcost64.json")==audit.A_STEPS, "A anchors")
    audit.closed(owner)
    audit.check_list(owner,listing,full=True)
    root = owner/"native"
    old = read(root/"ENTRY_PLAN.json")
    pins = dict(h.PINS,prompts=cap.Q64,donor_q32=h.PINS["prompts"],launcher=CAP,
                helper=mp.SOURCES["run_arm.py"],reader=mp.SOURCES["audit_probe.py"])
    ctx = SimpleNamespace(h=h,mp=mp,cap=cap,original=original,prompts=prompts,wire=wire,
                          verifier=verifier,env=env,scope=scope,env_sha=old["base_env_sha"],pins=pins)
    expected = dict(common(ctx,old["port"]),arm="A",plugins=h.BASE,plugin_sha=None)
    check(old==expected and not (root/"site").exists() and not (root/"pressure.jsonl").exists(),
          "A launch or plugin drift")
    check(read(root/"cleanup.json")==dict(pid=read(root/"pid.json")["pid"],server_exit=0),"A cleanup")
    ctx.a,ctx.raw,_ = audit.client(h,cap,verifier,root,prompts,"native")
    archived = read(helpers/"capacity_checked.json")
    check(archived["arm"]=="A" and archived["prompts_sha"]==cap.Q64 and
          all(ctx.a[k]==archived[k] for k in ("wall_s","output_tok_s","ttft_ms","tpot_ms",
                                             "e2e_ms","warm_apc","pressure")),
          "A raw receipts differ from frozen audit")
    return ctx


def expected(ctx,root,mode,port,proof):
    spec = plugin(mode)
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)/"candidate"
        temp.mkdir()
        additions,pins = ctx.mp.stage(ctx.h,temp,spec)
        additions = {k:v.replace(str(temp),str(root)) for k,v in additions.items()}
        files = {f.relative_to(temp):digest(f) for f in (temp/"site").rglob("*") if f.is_file()}
    plan = dict(common(ctx,port),arm="B",plugins=additions["VLLM_PLUGINS"],
                launcher_sha=digest(Path(__file__)),auditor_sha=digest(Path(audit.__file__)),
                mp_sha=MP,baseline=audit.BASELINE,baseline_manifest=audit.A_LIST,
                verification=proof,spec=spec,plugin_env=additions,plugin_hashes=pins)
    return plan,files


def check_site(root,files):
    items = list((root/"site").rglob("*"))
    check(not any(p.is_symlink() for p in items) and
          {p.relative_to(root):digest(p) for p in items if p.is_file()}==files, "plugin tree drift")


def start(ctx,mode,proof):
    h = ctx.h
    owner = h.owner_dir()
    check(owner.parent==ctx.scope and owner.name!=audit.BASELINE and
          sha_env(ctx.env)==ctx.env_sha, "MAIN scope or non-plugin environment drift")
    root = owner/"candidate"
    root.mkdir(mode=0o700)
    port = h.open_port()
    plan,files = expected(ctx,root,mode,port,proof)
    additions,pins = ctx.mp.stage(h,root,plan["spec"])
    check(additions==plan["plugin_env"] and pins==plan["plugin_hashes"],"plugin staging")
    check_site(root,files)
    h.write(root/"ENTRY_PLAN.json",plan)
    env = dict(ctx.env,**additions)
    # The transport keeps its 1500 s cap after readiness and subtracts
    # another 180 s for shutdown. Verification needs a separate startup
    # allowance for the model and graph build. Keep timing unchanged.
    stage_seconds = 2100 if mode=="verify" else 1710
    until = min(time.clock_gettime(time.CLOCK_BOOTTIME)+stage_seconds,
                read(ctx.scope/"window.json")["boottime_stop_seconds"]-100)
    proc = None

    def abort(*_):
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:
                pass
        raise SystemExit(124)

    def save(path,result):
        # Keep the native scheduler, sampling, transport and watcher intact.
        # Only label this client's own receipt as B before its first write.
        check(path==root/"client/CLIENT_RESULT.json" and result["arm"]=="native",
              "unexpected collector write")
        h.write(path,dict(result,arm="candidate"))

    previous = signal.signal(signal.SIGTERM,abort)
    try:
        proc = h.start(plan["argv"],env,root)
        h.write(root/"pid.json",dict(pid=proc.pid,start_ticks=int(Path(
            f"/proc/{proc.pid}/stat").read_text().rsplit(")",1)[1].split()[19])))
        h.ready(proc,f"http://127.0.0.1:{port}")
        print("Q64 candidate ready",mode,flush=True)
        os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
        transport = SimpleNamespace(KEYS=h.KEYS,ALIAS=h.ALIAS,write=save)
        ctx.cap.collect(transport,ctx.wire,ctx.prompts,port,root,until)
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        try:
            if proc is not None:
                h.stop(proc,root)
        finally:
            signal.signal(signal.SIGTERM,previous)
    check(proc.returncode==0,"server cleanup")


def reopen(ctx,owner,mode,proof,lists):
    owner = owner.resolve(strict=True)
    check(owner.parent==ctx.scope and owner.name!=audit.BASELINE,"wrong branch owner")
    audit.closed(owner)
    listing = lists/(owner.name+".evidence")
    audit.check_list(owner,listing,full=True)
    root = owner/"candidate"
    actual = read(root/"ENTRY_PLAN.json")
    plan,files = expected(ctx,root,mode,actual["port"],proof)
    check(actual==plan and not (root/"pressure.jsonl").exists(), "B entry drift")
    check_site(root,files)
    pid = read(root/"pid.json")
    check(pid["start_ticks"]>0 and read(root/"cleanup.json")==dict(pid=pid["pid"],server_exit=0),
          "B cleanup")
    b,rows,hits = audit.client(ctx.h,ctx.cap,ctx.verifier,root,ctx.prompts,"candidate")
    check(b["warm_apc"]==ctx.a["warm_apc"],"warmups")
    workers = audit.inspect_workers(root,plan["plugin_hashes"],hits,mode)
    report = dict(formal_comparison=False,diagnostic_only=True,mode=mode,owner=owner.name,
                  manifest_sha256=digest(listing),plugin_hashes=plan["plugin_hashes"],
                  verification=proof,workers=workers,A=ctx.a,B=b,prompts_sha=audit.FROZEN,
                  **audit.compare_streams(ctx.h.KEYS,ctx.raw,rows))
    if mode=="measure":
        report["changes"] = audit.changes(ctx.a,b)
        report["observed_saving_s"] = ctx.a["wall_s"]-b["wall_s"]
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","run","audit"))
    p.add_argument("--helpers",type=Path,required=True)
    p.add_argument("--frozen",type=Path,required=True)
    p.add_argument("--mode",choices=("verify","measure"),required=True)
    p.add_argument("--owner",type=Path,help="closed B stage for audit only")
    p.add_argument("--verified",type=Path,help="closed Q64 verify stage required for measure")
    p.add_argument("--lists",type=Path,default=Path.cwd(),help="external .evidence directory")
    args = p.parse_args()
    check((args.action=="audit")==bool(args.owner) and
          (args.mode=="measure")==bool(args.verified),"required owner or verification")
    ctx = setup(args.helpers.resolve(strict=True),args.frozen.resolve(strict=True))
    proof = None
    if args.verified:
        v = reopen(ctx,args.verified,"verify",None,args.lists)
        proof = {k:v[k] for k in ("owner","manifest_sha256","exact_streams","measured_exact",
                                   "plugin_hashes")}
    if args.action=="run":
        start(ctx,args.mode,proof)
        return
    if args.action=="plan":
        plan,_ = expected(ctx,Path("/plan/candidate"),args.mode,1,proof)
        result = dict(plan_only=True,authorized_run=False,mode=args.mode,
                      plugin_hashes=plan["plugin_hashes"],verification=proof,prompts_sha=audit.FROZEN,
                      native=ctx.a,caller_env_matches_A=sha_env(ctx.env)==ctx.env_sha)
    else:
        result = reopen(ctx,args.owner,args.mode,proof,args.lists)
    print(json.dumps(result,sort_keys=True,allow_nan=False),flush=True)
    if args.action=="audit" and result["exact_streams"]!=34:
        raise SystemExit(2)


if __name__=="__main__":
    main()

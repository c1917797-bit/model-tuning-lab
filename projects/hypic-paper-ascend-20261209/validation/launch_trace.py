"""Diagnostic only. Preserve the frozen prompts and MTP1, vary dispatch order."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import urllib.request


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True)


def prime(url, rows, out,trial):
    require(url.startswith("http://127.0.0.1:"), "loopback only")
    msg = dict(model="qwen38-27b", prompt=rows, temperature=0, seed=0,
               min_tokens=1, max_tokens=1, ignore_eos=True, return_token_ids=True,
               vllm_xargs=dict(hypic_probe_id="shared-apc-tail", hypic_mode="warm"))
    req = urllib.request.Request(url+"/v1/completions", data=json.dumps(msg).encode(),
                                 headers={"Content-Type":"application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=100) as resp:
        value = json.load(resp)
    require(value["usage"]["prompt_tokens"]==len(rows) and value["usage"]["completion_tokens"]==1,
            "incomplete shared prefix prime")
    write(out/"projection-prime.json", value)
    if not trial:
        return
    for i in range(4):
        row = json.loads((out/"workers"/f"projection-{i}.jsonl").read_text().splitlines()[-1])
        require(row["event"]=="warm" and row["admitted"] and row["request_id"]=="shared-apc-tail",
                "missing approval or admission")


def ordered(wire, order, delay=.018):
    """Align submissions after the donor's start barrier, without changing SSE requests."""
    import threading
    original = wire.request_case
    lock = threading.Condition()
    issued = 0
    def request(base,key,alias,prompt,root,deadline,barrier=None):
        if barrier is None:
            return original(base,key,alias,prompt,root,deadline)
        class Gate:
            def wait(self, timeout=None):
                nonlocal issued
                barrier.wait(timeout=timeout)
                with lock:
                    if not lock.wait_for(lambda: order[issued]==key,timeout):
                        raise TimeoutError("probe release order")
                    time.sleep(delay)
                    issued += 1
                    lock.notify_all()
        return original(base,key,alias,prompt,root,deadline,Gate())
    wire.request_case=request


def run():
    arm=sys.argv.pop(1)
    ordername=sys.argv.pop(1)
    require(arm in ("control","dev5","profile","replay") and (ordername in ("oldA","oldB") or (arm=="replay" and ordername=="simultaneous") or (arm=="control" and ordername=="observed")),"diagnostic arms")
    trial=arm=="dev5"
    owner = Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve(strict=True)
    root = owner.parent
    lease = root/"window.json"
    cfg = json.loads(lease.read_bytes())
    require(cfg["target"]=="yyp/ma" and cfg["exclusive"] and cfg["physical_npu"]==[2,3,4,5]
            and cfg["logical_npu"]==[0,1,2,3] and Path("/proc/sys/kernel/random/boot_id").read_text().strip()==cfg["boot_id"]
            and time.clock_gettime(time.CLOCK_BOOTTIME)+3600 < cfg["boottime_stop_seconds"], "lease")
    require(not any(k.startswith("HYPIC_") for k in os.environ), "clean owner")
    site = root/"hypic-plugin-engineering"/"iso05"/"site"
    code = site/"hypic_ascend"
    h = hashlib.sha256()
    for path in sorted(code.rglob("*.py")):
        h.update(path.relative_to(code).as_posix().encode()+b"\x00"+bytes.fromhex(sha(path)))
    require(h.hexdigest()=="9fa75d60e0dfb59c0edf230a440ed3ec54a44373e47f5aa94feb58dde625b54c", "HYPIC source drift")
    source = root.parents[2]/"qwen36-bole-migration.WWGkYAlr"/"v030-layer0-b32-active-row-raw-v3.YapcubKY"
    require(sha(source/"launch_native_mtp1_control.py")=="8580ad898c6dd80dd208027b714831b49b7f43b8c2471c076b67a994f241b818"
            and sha(source/"launch_candidate_raw.py")=="202ad4dd6a38322f513d2027b6795ebf2b6f38fcf9d04b95975c10272ee011c8", "launcher")
    sys.path.insert(0,str(source))
    import launch_native_mtp1_control as ctrl
    ctrl.SCOPE = "trace-"+arm+"-"+ordername
    native = ctrl.load_donor()
    stock = native.EXEC/"qwen38-v030-c32-admission.a2UKXhD5"/"timed_c32_client.py"
    pin = native.PINS.pop(native.TIMED)
    require(sha(stock)==pin, "transport")
    native.TIMED=stock
    native.PINS[stock]=pin
    native.check_sources()
    sys.modules["timed_c32_client"]=native.load(stock,"timed_c32_client")
    frozen = native.EXEC/"qwen38-c32-frozen-tokens.json"
    require(sha(frozen)=="d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99","inputs")
    packet = json.loads(frozen.read_bytes())
    rows = packet["warmup"] + packet["requests"]
    require(len(rows)==34 and packet["prefix_tokens"]==16384 and
            all(r[:16384]==rows[0][:16384] for r in rows), "common prefix")
    body = rows[0][16128:16384]
    digest = hashlib.sha256(json.dumps(body,separators=(",",":")).encode()).hexdigest()
    trace_site=Path(__file__).resolve().parent/"observer"
    profile=arm=="profile"
    replay=arm=="replay"
    simultaneous=ordername=="simultaneous"
    observer="gdn_layer_replay" if replay else ("bound_bs" if profile else "trace_bs")
    trace_meta=json.loads((trace_site/"maps.json").read_bytes())
    if profile:
        trace_site=trace_site.parent/"probe_site"
    elif replay:
        trace_site=trace_site.parent/"replay_site"
    reconstructed=ordername=="observed"
    if reconstructed:
        source_arm=Path(os.environ["REPLAY_OBSERVED_STAGE"]).resolve(strict=True)
        require(source_arm.parent==root and (source_arm/"exit_code").read_text().strip()=="0",
                "expected completed observed stage")
        orders=[]
        for rank in range(4):
            path=source_arm/"candidate"/"trace"/f"rank-{rank}.jsonl"
            orders.append([v["key"] for raw in path.read_text().splitlines()
                           for v in json.loads(raw)["rows"] if v["start"]==16128])
        order=orders[0]
        require(all(v==order for v in orders),"different observed order across ranks")
    else:
        order=None if simultaneous else trace_meta[ordername]
    require(simultaneous or sorted(order)==[f"request-{i:02}" for i in range(32)],"order")
    load = native.load
    def current(path, name):
        mod = load(path,name)
        if path == native.GEOMETRY:
            require(mod.PINS.pop(mod.STOCK)==pin,"geometry pin")
            mod.STOCK=stock
            mod.PINS[stock]=pin
            raw=mod.load
            def wrapped(path, tag):
                item=raw(path,tag)
                if Path(path)==stock:
                    ordered(item,order,.030 if reconstructed else .018)
                return item
            if not simultaneous:
                mod.load=wrapped
        if path == native.BASE:
            orig = mod.BUNDLE/"BINDING.json"
            require(sha(orig)==native.BINDING,"binding")
            binding = json.loads(orig.read_bytes())
            require(binding["files"]["frozen"]["sha256"]==sha(frozen)
                    and binding["files"]["timed_client"]["sha256"]==pin,"bound inputs and client")
            binding["files"].update(timed_client=ctrl.ref(stock),window=ctrl.ref(lease))
            mod.BUNDLE=owner
            write(owner/"BINDING.json", binding)
            native.BINDING=sha(owner/"BINDING.json")
        return mod
    native.load=current
    if "--control-client" in sys.argv:
        return ctrl.collect(native)
    require(sys.argv[1:] in ([],["--plan-only"]), "diagnostic only")
    output=owner/("candidate" if trial or replay else "native")
    server=native.server_argv
    def argv(*args):
        return [*server(*args),"--speculative-config",'{"method":"qwen3_5_mtp","num_speculative_tokens":1}']
    native.server_argv=argv
    submit = native.write_json
    def write_entry(path,result):
        if path.name=="ENTRY_PLAN.json":
            if replay:
                result["sampler_sha256"]=sha(trace_site.parent/"observer"/"trace_bs.py")
            result.update(arm=ctrl.SCOPE,candidate_installed=trial or replay,formal_comparison=False,
                          plugin_sha256=h.hexdigest() if trial else (sha(trace_site/f"{observer}.py") if replay else None), public_sha256=None if simultaneous or reconstructed else digest,
                          reconstructed_native=reconstructed, primed_rows=0 if simultaneous or reconstructed else len(body), simultaneous=simultaneous,
                          requested_order=order,observer_sha256=sha(trace_site/f"{observer}.py"),
                          launcher_ref=ctrl.ref(__file__),candidate_comparison_qualified=False,
                          binding_ref=ctrl.ref(owner/"BINDING.json"))
        submit(path,result)
    native.write_json=write_entry
    def launch(cmd, *args, **kw):
        env=kw["env"]
        require(not env.get("PYTHONPATH") and "hypic_ascend" not in env["VLLM_PLUGINS"],"unexpected plugin")
        env.update(PYTHONPATH=str(trace_site), VLLM_PLUGINS=env["VLLM_PLUGINS"]+","+observer,
                   TRACE_DIR=str(output/"trace"))
        if replay:
            env["GDN_PROBE"]="verify"
            env["PYTHONPATH"]+=":"+str(trace_site.parent/"observer")
        if trial:
            env.update(PYTHONPATH=str(trace_site)+":"+str(site),VLLM_PLUGINS=env["VLLM_PLUGINS"]+",hypic_ascend",
                       HYPIC_ENABLE="1",HYPIC_MODE="projection",HYPIC_VERIFY="1",
                       HYPIC_PUBLIC_SHA256=digest,HYPIC_RECEIPTS=str(output/"workers"),
                       HYPIC_PHYSICAL_NPUS="2,3,4,5")
        return subprocess.Popen(cmd,*args,**kw)
    def client(cmd,*args,**kw):
        command=ctrl.stock_client(native,cmd)
        command[2:3]=[str(Path(__file__).resolve()),arm,ordername]
        if not simultaneous and not reconstructed and "--plan-only" not in command:
            prime(command[command.index("--url")+1],body,output,trial)
        return subprocess.run(command,*args,**kw)
    native.subprocess=SimpleNamespace(Popen=launch,run=client)
    def close(output,args,identity,geometry,raw,error,prefix):
        clean = json.loads((output/"CLEANUP.json").read_bytes()) if (output/"CLEANUP.json").exists() else {}
        complete = (error is None and not clean.get("members_after") and clean.get("server_exit_code")==0
                    and geometry.is_file() and raw.is_file() and prefix.is_file())
        values=json.loads(geometry.read_bytes())["metrics"] if geometry.is_file() else {}
        receipt="PROJECTION_ARM.json" if trial else ("REPLAY_PROBE.json" if replay else "NATIVE_RAW_ARM_RESULT.json")
        write(output/receipt,
              dict(complete=complete,error=error,formal_comparison=False,metrics=values,
                   candidate_activated=None if trial or replay else False,
                                                geometry=ctrl.ref(geometry) if geometry.is_file() else None))
        return 0 if complete else 3
    native.diagnostic_result=close
    sys.argv=[__file__,"--output",str(output),"--phase-seconds","2700",*sys.argv[1:]]
    return native.main()


if __name__=="__main__":
    raise SystemExit(run())

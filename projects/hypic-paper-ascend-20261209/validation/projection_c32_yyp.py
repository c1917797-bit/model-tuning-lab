"""Use the verified yyp SSE/owner stack for one diagnostic HYPIC arm.

Keep the upstream server and client unmodified. Bind the independent wheel in
the server environment only. Do not treat this diagnostic as a matched round.
"""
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


def prime(url, rows, out):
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
    for i in range(4):
        row = json.loads((out/"workers"/f"projection-{i}.jsonl").read_text().splitlines()[-1])
        require(row["event"]=="warm" and row["admitted"] and row["request_id"]=="shared-apc-tail",
                "missing approval or admission")


def run():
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
    ctrl.SCOPE = "hypic-projection-mtp1"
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
    load = native.load
    def current(path, name):
        mod = load(path,name)
        if path == native.GEOMETRY:
            require(mod.PINS.pop(mod.STOCK)==pin,"geometry pin")
            mod.STOCK=stock
            mod.PINS[stock]=pin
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
    output=owner/"candidate"
    server=native.server_argv
    def argv(*args):
        return [*server(*args),"--speculative-config",'{"method":"qwen3_5_mtp","num_speculative_tokens":1}']
    native.server_argv=argv
    submit = native.write_json
    def write_entry(path,result):
        if path.name=="ENTRY_PLAN.json":
            result.update(arm=ctrl.SCOPE,candidate_installed=True,formal_comparison=False,
                          plugin_sha256=h.hexdigest(), public_sha256=digest, primed_rows=len(body),
                          launcher_ref=ctrl.ref(__file__),candidate_comparison_qualified=False,
                          binding_ref=ctrl.ref(owner/"BINDING.json"))
        submit(path,result)
    native.write_json=write_entry
    def launch(cmd, *args, **kw):
        env=kw["env"]
        require(not env.get("PYTHONPATH") and "hypic_ascend" not in env["VLLM_PLUGINS"],"unexpected plugin")
        env.update(PYTHONPATH=str(site),VLLM_PLUGINS=env["VLLM_PLUGINS"]+",hypic_ascend",
                   HYPIC_ENABLE="1",HYPIC_MODE="projection",HYPIC_VERIFY="1",
                   HYPIC_PUBLIC_SHA256=digest,HYPIC_RECEIPTS=str(output/"workers"),
                   HYPIC_PHYSICAL_NPUS="2,3,4,5")
        return subprocess.Popen(cmd,*args,**kw)
    def client(cmd,*args,**kw):
        command=ctrl.stock_client(native,cmd)
        command[2]=str(Path(__file__).resolve())
        if "--plan-only" not in command:
            prime(command[command.index("--url")+1],body,output)
        return subprocess.run(command,*args,**kw)
    native.subprocess=SimpleNamespace(Popen=launch,run=client)
    def close(output,args,identity,geometry,raw,error,prefix):
        clean = json.loads((output/"CLEANUP.json").read_bytes()) if (output/"CLEANUP.json").exists() else {}
        complete = (error is None and not clean.get("members_after") and clean.get("server_exit_code")==0
                    and geometry.is_file() and raw.is_file() and prefix.is_file())
        write(output/"PROJECTION_ARM.json",dict(complete=complete,error=error,formal_comparison=False,
                                                geometry=ctrl.ref(geometry) if geometry.is_file() else None))
        return 0 if complete else 3
    native.diagnostic_result=close
    sys.argv=[__file__,"--output",str(output),"--phase-seconds","2700",*sys.argv[1:]]
    return native.main()


if __name__=="__main__":
    raise SystemExit(run())

"""Run one predeclared simultaneous HTTP MTP1 arm on the existing yyp host."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True)


def run():
    arm=sys.argv.pop(1)
    campaign=Path(__file__).resolve().parent
    plan=json.loads((campaign/"design.json").read_bytes())
    require(arm in plan["order"] and sha(Path(__file__))==plan["launcher_sha256"],"plan or launcher")
    for item in plan["qualifications"]:
        require(sha(Path(item["path"]))==item["sha256"],"long check")
    trial=arm[0]=="B"
    site=campaign/"site"
    plugin=site/"gdn_layer_replay.py"
    require(sha(plugin)==plan["plugin_sha256"],"plugin drift")
    owner = Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve(strict=True)
    root = owner.parent
    lease = root/"window.json"
    cfg = json.loads(lease.read_bytes())
    require(cfg["target"]=="yyp/ma" and cfg["exclusive"] and cfg["physical_npu"]==[2,3,4,5]
            and cfg["logical_npu"]==[0,1,2,3] and Path("/proc/sys/kernel/random/boot_id").read_text().strip()==cfg["boot_id"]
            and time.clock_gettime(time.CLOCK_BOOTTIME)+3600 < cfg["boottime_stop_seconds"], "lease")
    require(not any(k.startswith("HYPIC_") for k in os.environ), "clean owner")
    source = root.parents[2]/"qwen36-bole-migration.WWGkYAlr"/"v030-layer0-b32-active-row-raw-v3.YapcubKY"
    require(sha(source/"launch_native_mtp1_control.py")=="8580ad898c6dd80dd208027b714831b49b7f43b8c2471c076b67a994f241b818"
            and sha(source/"launch_candidate_raw.py")=="202ad4dd6a38322f513d2027b6795ebf2b6f38fcf9d04b95975c10272ee011c8", "launcher")
    sys.path.insert(0,str(source))
    import launch_native_mtp1_control as ctrl
    ctrl.SCOPE = "formal-pair-"+arm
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
    require(sys.argv[1:] in ([],["--plan-only"]), "unsupported arguments")
    output=owner/("candidate" if trial else "native")
    server=native.server_argv
    def argv(*args):
        return [*server(*args),"--speculative-config",'{"method":"qwen3_5_mtp","num_speculative_tokens":1}']
    native.server_argv=argv
    submit = native.write_json
    def write_entry(path,result):
        if path.name=="ENTRY_PLAN.json":
            result.update(arm=arm, candidate_installed=trial, formal_comparison=True,
                          protocol=plan["protocol"], performance_stage="paired_measurement",
                          plugin_sha256=sha(plugin) if trial else None,
                          launcher_sha256=sha(Path(__file__)), design_sha256=sha(campaign/"design.json"),
                          primed_rows=0, ordered=False, simultaneous=True, profiling=False,
                          verify=False, sampler_trace=False, launcher_ref=ctrl.ref(__file__),
                          candidate_comparison_qualified=True, binding_ref=ctrl.ref(owner/"BINDING.json"))
        submit(path,result)
    native.write_json=write_entry
    def launch(cmd, *args, **kw):
        env=kw["env"]
        require(not env.get("PYTHONPATH") and "hypic_ascend" not in env["VLLM_PLUGINS"],"unexpected plugin")
        require(not any(k.startswith("GDN_") or k=="TRACE_DIR" for k in env)
                and "gdn_layer_replay" not in env["VLLM_PLUGINS"],"observer or external replay")
        if trial:
            env.update(PYTHONPATH=str(site),VLLM_PLUGINS=env["VLLM_PLUGINS"]+",gdn_layer_replay",
                       GDN_REPLAY="1",GDN_REPLAY_RECEIPTS=str(output/"workers"))
        write(output/"PLUGINS.json",dict(plugins=env["VLLM_PLUGINS"], arm=arm,
                                         profiler=False, sampler_trace=False))
        return subprocess.Popen(cmd,*args,**kw)
    def client(cmd,*args,**kw):
        command=ctrl.stock_client(native,cmd)
        command[2:3]=[str(Path(__file__).resolve()),arm]
        return subprocess.run(command,*args,**kw)
    native.subprocess=SimpleNamespace(Popen=launch,run=client)
    def close(output,args,identity,geometry,raw,error,prefix):
        clean = json.loads((output/"CLEANUP.json").read_bytes()) if (output/"CLEANUP.json").exists() else {}
        complete = (error is None and not clean.get("members_after") and clean.get("server_exit_code")==0
                    and geometry.is_file() and raw.is_file() and prefix.is_file())
        values=json.loads(geometry.read_bytes())["metrics"] if geometry.is_file() else {}
        hit=False
        if complete and trial:
            ticks=json.loads(geometry.read_bytes())["pure_stock_MTP1_BS32_64_ticks"]
            hit=ticks>4
            for i in range(4):
                records=list(map(json.loads,(output/"workers"/f"graph-{i}.jsonl").read_text().splitlines()))
                hit=hit and len(records)==ticks and all(
                    rec["step"]==k and rec["rank"]==i and rec["checked"]==0 and
                    rec["layers"]==rec["graphs"]==(0 if k<=4 else 48) and
                    rec["plugin_sha256"]==plan["plugin_sha256"] for k,rec in enumerate(records,1))
            complete=bool(hit)
        write(output/"NATIVE_RAW_ARM_RESULT.json",
              dict(complete=complete,error=error,formal_comparison=True,metrics=values,
                   candidate_activated=hit,
                                                geometry=ctrl.ref(geometry) if geometry.is_file() else None))
        return 0 if complete else 3
    native.diagnostic_result=close
    sys.argv=[__file__,"--output",str(output),"--phase-seconds","2700",*sys.argv[1:]]
    return native.main()


if __name__=="__main__":
    raise SystemExit(run())

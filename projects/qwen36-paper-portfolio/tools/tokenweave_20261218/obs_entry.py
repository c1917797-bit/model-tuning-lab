"""One freely scheduled sampler observation per MAIN owner. See OBSERVE.md."""
import argparse
import json
import os
from pathlib import Path
import signal
import tempfile
import time
from types import SimpleNamespace

import free_compare as fc
import q64_live as q64
from q64_audit import check, digest, read

HERE = Path(__file__).resolve().parent
Q32 = "ppas-q32-A-probe02.zpMY6PPS"
SOURCES = {"tw_live.py":"dacca55148ad9e2ee0e83ccbb2c92ce5006fe773bdc4edbe8789dca76a259184",
           "tw_stream.py":"883b933b7f85e8cef6cc87a3ca3eace4938a0da3954631e5571cb72e93aac60a",
           "tw_capture.py":"ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000"}


def spec(role,length):
    check(role in ("Aobs","Bobs") and length in fc.INPUTS,"observer scope")
    observer = dict(key="q38_observe",module="tw_observe",files=["tw_observe.py","tw_capture.py"],
                    env={"Q38_OBSERVE":"$TRACE","Q38_OBSERVE_LENGTH":str(length)})
    plugins = [observer]
    if role=="Bobs":
        # tw_capture is already installed in the same private site directory.
        plugins.append(dict(key="q38_weave",module="tw_live",files=["tw_live.py","tw_stream.py"],
                       env={"Q38_WEAVE_DIR":"$TRACE","Q38_WEAVE_MODE":"measure"}))
    return dict(plugins=plugins)


def setup(helpers,length,frozen):
    if length==65536:
        check(frozen is not None,"Q64 requires the original frozen file")
        ctx = q64.setup(helpers,frozen)
        ctx.baseline = q64.audit.BASELINE
    else:
        check(length==32768 and frozen is None,"Q32 uses the native frozen file")
        src = HERE/"mp_run.py"
        if not src.is_file():
            src = HERE.parent/"mixed_q38_20261218"/"mp_run.py"
        mp = q64.load(src,q64.MP)
        mp.HERE = HERE
        h,probe = mp.helpers(helpers)
        original,prompts = h.inputs()
        probe.load_transport()
        ctx = SimpleNamespace(h=h,mp=mp,original=original,prompts=prompts,env=h.environment(),
                              scope=h.LEGACY.parents[2].resolve(strict=True),baseline=Q32,pins=h.PINS)
    ctx.length = length
    native = ctx.scope/ctx.baseline/"native"
    old = read(native/"ENTRY_PLAN.json")
    fc.identity(native,old,False)
    ctx.env_sha = old["base_env_sha"]
    check(read(native.parent/"exit_code")==0 and old["pins"]==ctx.pins
          and old["argv"]==command(ctx,old["port"]) and ctx.env["VLLM_PLUGINS"]==fc.BASE
          and "PYTHONPATH" not in ctx.env, "baseline mismatch")
    return ctx


def command(ctx,port):
    if ctx.length==65536:
        return ctx.cap.command(ctx.h,ctx.original,port,8064)
    return ctx.h.command(ctx.original,port,8064,"FULL_DECODE_ONLY")


def expected(ctx,root,role,port):
    check(type(port) is int and 0<port<65536,"port")
    plugins = spec(role,ctx.length)
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)/role
        temp.mkdir()
        env,pins = ctx.mp.stage(ctx.h,temp,plugins)
        env = {k:v.replace(str(temp),str(root)) for k,v in env.items()}
        files = {f.relative_to(temp):digest(f) for f in (temp/"site").rglob("*") if f.is_file()}
    check(all(value==SOURCES[name] for name,value in pins.items() if name!="tw_observe.py"),
          "unqualified TokenWeave source")
    return dict(arm=role,diagnostic_only=True,formal_comparison=False,simultaneous=True,
                argv=command(ctx,port),port=port,pins=ctx.pins,base_env_sha=ctx.env_sha,
                baseline=ctx.baseline,spec=plugins,plugin_env=env,plugin_hashes=pins,
                launcher_sha=digest(Path(__file__)),window_sha=digest(ctx.scope/"window.json"),
                mp_sha=q64.MP),files


def run(ctx,role):
    h = ctx.h
    owner = h.owner_dir()
    check(owner.parent==ctx.scope and owner.name!=ctx.baseline and
          q64.sha_env(ctx.env)==ctx.env_sha,"MAIN scope or non-plugin environment")
    root = owner/role
    root.mkdir(mode=0o700)
    port = h.open_port()
    plan,files = expected(ctx,root,role,port)
    additions,pins = ctx.mp.stage(h,root,plan["spec"])
    check(additions==plan["plugin_env"] and pins==plan["plugin_hashes"],"plugin staging")
    q64.check_site(root,files)
    h.write(root/"ENTRY_PLAN.json",plan)
    env = dict(ctx.env,**additions)
    until = min(time.clock_gettime(time.CLOCK_BOOTTIME)+2100,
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
        check(path==root/"client/CLIENT_RESULT.json" and result["arm"]=="native","client role")
        h.write(path,dict(result,arm=role))

    previous = signal.signal(signal.SIGTERM,abort)
    try:
        proc = h.start(plan["argv"],env,root)
        h.write(root/"pid.json",dict(pid=proc.pid,start_ticks=int(Path(
            f"/proc/{proc.pid}/stat").read_text().rsplit(")",1)[1].split()[19])))
        base = f"http://127.0.0.1:{port}"
        h.ready(proc,base)
        print("observer ready",role,ctx.length,flush=True)
        os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
        if ctx.length==65536:
            transport = SimpleNamespace(KEYS=h.KEYS,ALIAS=h.ALIAS,write=save)
            ctx.cap.collect(transport,ctx.wire,ctx.prompts,port,root,until)
        else:
            h.collect(base,ctx.prompts,root/"client",until)
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        try:
            if proc is not None:
                h.stop(proc,root)
        finally:
            signal.signal(signal.SIGTERM,previous)
    check(proc.returncode==0,"server cleanup")


def options(parser):
    parser.add_argument("length",type=int,choices=(32768,65536))
    parser.add_argument("--helpers",type=Path,required=True)
    parser.add_argument("--frozen",type=Path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run"))
    parser.add_argument("role",choices=("Aobs","Bobs"))
    options(parser)
    a = parser.parse_args()
    ctx = setup(a.helpers,a.length,a.frozen)
    if a.action=="run":
        run(ctx,a.role)
    else:
        plan,_ = expected(ctx,Path("/plan")/a.role,a.role,1)
        print(json.dumps(dict(plan_only=True,authorized_run=False,role=a.role,length=a.length,
              simultaneous=True,plugins=plan["plugin_env"]["VLLM_PLUGINS"],
              pins=plan["plugin_hashes"],base_env_match=q64.sha_env(ctx.env)==ctx.env_sha)))


if __name__=="__main__":
    main()

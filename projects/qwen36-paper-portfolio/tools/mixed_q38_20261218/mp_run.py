"""Run a diagnostic B using the exact frozen Q32 transport and native plan."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
SOURCES = {"run_arm.py":"21def963bddbedab6134fd450ff7424821be313f0b916c189346a7a5232ab237",
           "audit_probe.py":"dd02030f007854b74856b6e830b7b264701025df8054ef669b36d95742c9d911"}


def helpers(root):
    for name,pin in SOURCES.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("unmatched transport "+name)
    sys.path.insert(0,str(root.resolve()))
    import run_arm as h
    import audit_probe as audit
    if any(Path(m.__file__).resolve().parent != root.resolve() for m in (h,audit)):
        raise ValueError("wrong helper path")
    return h,audit


def stage(h, root, spec):
    site = root/"site"
    site.mkdir(mode=0o700)
    plugins = []
    hashes = {}
    env = {"PYTHONPATH":str(site)}
    for entry in spec["plugins"]:
        key, module = entry["key"], entry["module"]
        h.check(key.isidentifier() and module.isidentifier() and key not in plugins,"plugin key")
        plugins.append(key)
        info = site/(key+"-0.1.dist-info")
        info.mkdir()
        (info/"METADATA").write_text(f"Metadata-Version: 2.1\nName: {key}\nVersion: 0.1\n")
        (info/"entry_points.txt").write_text(f"[vllm.general_plugins]\n{key} = {module}:register\n")
        for file in entry.get("files",[module+".py"]):
            h.check(Path(file).name==file and file.endswith(".py"),"source")
            with (site/file).open("xb") as out:
                out.write((HERE/file).read_bytes())
            hashes[file]=h.sha(site/file)
        trace = root/key
        trace.mkdir(mode=0o700)
        for k,v in entry["env"].items():
            h.check(k.startswith(("Q38_","GDN_PREFILL_","GDN_SPLIT_")) and k not in env,"plugin environment")
            env[k] = v.replace("$TRACE",str(trace)).replace("$FROZEN",str(h.EXEC/"qwen38-c32-frozen-tokens.json"))
    env["VLLM_PLUGINS"]=h.BASE+","+",".join(plugins)
    return env,hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("plan","run"))
    parser.add_argument("helpers",type=Path)
    parser.add_argument("spec",type=Path)
    a=parser.parse_args()
    h,audit=helpers(a.helpers)
    spec=h.read(a.spec)
    original,rows=h.inputs()
    wire,_=audit.load_transport()
    ordered=spec.get("ordered_ms")
    h.check(ordered is None or ordered==30,"unsupported ordered diagnostic")
    if ordered:
        from ordered_client import collect_ordered, GAP_NS
        h.check(GAP_NS==ordered*1000000,"unexpected spacing")
    env=h.environment()
    base_sha=hashlib.sha256(json.dumps(env,sort_keys=True).encode()).hexdigest()
    a0=h.LEGACY.parents[2]/"ppas-q32-A-probe02.zpMY6PPS"
    base=h.read(a0/"native/ENTRY_PLAN.json")
    port=base["port"] if a.mode=="plan" else h.open_port()
    cmd=h.command(original,port,8064,"FULL_DECODE_ONLY")
    h.check(h.read(a0/"exit_code")==0 and base["plugins"]==h.BASE
            and base["argv"]==h.command(original,base["port"],8064,"FULL_DECODE_ONLY")
            and base["pins"]==h.PINS,"donor")
    if a.mode=="plan":
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            _, hashes=stage(h,Path(tmp),spec)
        print(json.dumps(dict(plan_only=True,hashes=hashes,inputs=len(rows))),flush=True)
        return
    root=h.owner_dir()
    h.check(base["base_env_sha"]==base_sha,"native environment changed")
    path=root/"candidate"
    path.mkdir(mode=0o700)
    additions,hashes=stage(h,path,spec)
    env.update(additions)
    until=min(h.read(root.parent/"window.json")["boottime_stop_seconds"],
              time.clock_gettime(time.CLOCK_BOOTTIME)+1800)
    h.write(path/"ENTRY_PLAN.json",dict(arm="B",argv=cmd,pins=h.PINS,port=port,
            formal_comparison=False, spec=spec, plugin_env=additions,plugin_hashes=hashes,
            simultaneous=not ordered, ordered_sha=h.sha(HERE/"ordered_client.py") if ordered else None,
            launcher_sha=h.sha(Path(__file__)),base_env_sha=base_sha,baseline=a0.name,
            window_sha=h.sha(root.parent/"window.json")))
    proc=None
    def abort(*_):
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:
                pass
        raise SystemExit(124)
    signal.signal(signal.SIGTERM,abort)
    proc=h.start(cmd,env,path)
    try:
        h.write(path/"pid.json",dict(pid=proc.pid,start_ticks=Path(f"/proc/{proc.pid}/stat").read_text().split()[21]))
        url=f"http://127.0.0.1:{port}"
        h.ready(proc,url)
        print("B ready",flush=True)
        os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
        if ordered:
            collect_ordered(h,wire,url,rows,path/"client",until,a0/"native/client")
        else:
            h.collect(url,rows,path/"client",until)
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        h.stop(proc,path)
    h.check(proc.returncode==0,"server cleanup")


if __name__=="__main__":
    main()

"""Build the ALT plus fixed head-first GDN diagnostic. Never edit the original deployment."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = "f57065e79ddd85a8240efa0fc5c4750b289fb376bae894c60bae2afa0c489a09"
MANIFEST = "LEAN_VARIANT.json"
GDN = {
    "gdn_candidate.py": "938faf05f09af84f7b12fa2ffc98b28e8b55f548758bc2961b0bb6aa0cbed4ff",
    "gdn_prefill_probe.py": "d3b521ed8df2bb70a947c8d8504e7b29715006823563434037972e34e485336f",
    "audit.py": "413d326a1d2d3f974852f965cf16418e2688746b38588492a23ea582608ee49f",
}
TW = ["tw_live.py", "tw_stream.py", "tw_capture.py", "tw_lean.py"]
SITE = TW + ["gdn_prefill_probe.py", "gdn_candidate.py"]

# In timing runs emit only CPU metadata after each prefill. Generation replay
# can be logged as decoding, so engine counters alone cannot prove coverage.
STEP_LOG = '''            print(json.dumps(dict(requests=len(counts),scheduled=sum(counts.values()),
                                  spec=len(scheduler_output.scheduled_spec_decode_tokens or {}),
                                  taken=step["taken"],qrows=step["qrows"])),file=trace)
            if (not recorded and step["hit"] is not None'''

# Three existing boundaries are disjoint: FX model forward, scheduler-driven
# execute_model and the adapter returning FLA output plus the new FP32 state.
HOOK = '''
def _gdn21(verify):
    from vllm_ascend.worker.worker import NPUWorker
    root = Path(os.environ["Q38_WEAVE_DIR"]) / "gdn21"
    check(root.is_absolute() and not any(os.getenv(k) for k in (
        "GDN_PREFILL_MODE","GDN_PREFILL_CANDIDATE","GDN_PREFILL_CANDIDATE_SPLIT_TRACE",
        "GDN_SPLIT_MODE")), "unexpected GDN override")
    load = NPUWorker.load_model
    check(not any(getattr(load, k, False) for k in (
        "_gdn_candidate", "_gdn_prefill_probe", "_gdn21")), "overlapping GDN plugins")

    @wraps(load)
    def load_model(worker,*args,**kw):
        result = load(worker,*args,**kw)
        from vllm.distributed import get_pcp_group
        import gdn_candidate as candidate
        import gdn_prefill_probe as probe
        check(get_pcp_group().world_size == 1, "GDN expects PCP1")
        for module, name, pin in ((probe,"gdn_prefill_probe.py","__PROBE__"),
                                  (candidate,"gdn_candidate.py","__CANDIDATE__")):
            check(Path(module.__file__).resolve() == Path(__file__).resolve().with_name(name)
                  and sha(module.__file__)==pin, "GDN import drift")
        root.mkdir(mode=0o700,parents=True,exist_ok=True)
        if verify:
            probe.attach(worker.model_runner,"verify",root,1)
        else:
            candidate.attach(worker,root,None)
        return result

    load_model._gdn21=True
    NPUWorker.load_model=load_model


'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_source(path, pin=None, lf=False):
    if path.is_symlink() or not path.is_file():
        raise ValueError("invalid input "+str(path))
    data = path.read_bytes()
    if lf:
        data = data.replace(b"\r\n",b"\n")
    if pin and sha(data)!=pin:
        raise ValueError("source drift "+str(path))
    return data


def edit(data, old, new):
    key = old.encode()
    if data.count(key)!=1:
        raise ValueError("ambiguous anchor: "+old)
    return data.replace(key,new.encode())


def render(parent, gdn):
    if parent.is_symlink() or gdn.is_symlink():
        raise ValueError("unexpected symlink")
    spec = json.loads(read_source(parent/MANIFEST,PARENT))
    if (spec["verify_buffers"],spec["measure_buffers"],spec["measure_host_depth"],
        spec["internal_residual_edges"])!=(6,6,2,62):
        raise ValueError("wrong parent workspace or edges")
    files = {k:read_source(parent/k,v) for k,v in spec["files"].items()}
    for name,pin in GDN.items():
        key = "gdn21_original.py" if name=="audit.py" else name
        files[key] = read_source(gdn/name,pin,lf=True)
    files["gdn21_audit.py"] = read_source(HERE/"gdn21_audit.py",lf=True)
    # Do not spend the one timing receipt on a warmup. Keep all arithmetic,
    # fallbacks, scatter ownership, scheduler and split=None unchanged.
    candidate = edit(files["gdn_candidate.py"],
        "    recorded = False",
        '    recorded = False\n    trace = dest.with_suffix(".jsonl").open("x",buffering=1)')
    candidate = edit(candidate, "step = dict(hit=None,", "step = dict(hit=None,taken=0,qrows=None,")
    candidate = edit(candidate,
        'if not recorded and step["hit"] is None:',
        'step["taken"] += 1\n'
        '        if step["qrows"] is None:\n'
        '            step["qrows"] = q.shape[1]\n'
        '        if not recorded and step["mixed"] and step["hit"] is None:')
    files["gdn_candidate.py"] = edit(candidate,
        '            if (not recorded and step["hit"] is not None', STEP_LOG)
    hook = HOOK.replace("__PROBE__",GDN["gdn_prefill_probe.py"]).replace(
        "__CANDIDATE__",sha(files["gdn_candidate.py"]))
    live = edit(files["tw_live.py"],"def register():",hook+"def register():")
    files["tw_live.py"] = edit(live,"    cache={}","    _gdn21(verify)\n    cache={}")
    for mode in ("measure","verify"):
        path = mode+".json"
        doc = json.loads(files[path])
        plugin, = doc["plugins"]
        if plugin!={"key":"q38_weave","module":"tw_live","files":TW,
                    "env":{"Q38_WEAVE_DIR":"$TRACE","Q38_WEAVE_MODE":mode}}:
            raise ValueError("parent spec")
        plugin["files"]=SITE
        files[path] = (json.dumps(doc,separators=(",",":"))+"\n").encode()
    for path in ("audit_live.py","q64_live.py","q64_audit.py"):
        files[path]=edit(files[path],json.dumps(TW),json.dumps(SITE))
    files["audit_live.py"]=edit(files["audit_live.py"],
        "    return dict(mode=mode,selected_rows=",
        "    from gdn21_audit import inspect_gdn\n"
        "    return dict(mode=mode,gdn21=inspect_gdn(b,pins,mode),selected_rows=")
    files["q64_audit.py"]=edit(files["q64_audit.py"],
        "    return dict(mode=mode, trace_sha256=",
        "    from gdn21_audit import inspect_gdn\n"
        "    return dict(mode=mode, gdn21=inspect_gdn(root,pins,mode), trace_sha256=")
    for name,data in files.items():
        if name.endswith(".py"):
            compile(data,name,"exec")
    spec.update(gdn21_base=PARENT,gdn21_fixed_sources=GDN,
                gdn21_generator=sha(read_source(HERE/"gdn21_deploy.py",lf=True)),
                files={k:sha(v) for k,v in files.items()})
    files[MANIFEST]=(json.dumps(spec,indent=2,sort_keys=True)+"\n").encode()
    return files


def deploy(parent,out,gdn,create):
    files=render(parent,gdn)
    if create:
        out.mkdir(mode=0o700,parents=False,exist_ok=False)
        for k,data in files.items():
            with (out/k).open("xb") as fp:
                fp.write(data)
    if not out.is_dir() or out.is_symlink():
        raise ValueError("invalid deployment")
    for p in out.iterdir():
        if p.is_symlink() or not p.is_file() or (p.name not in files and p.suffix in
                (".py",".sh",".pyc",".pyd",".so",".pth",".zip")):
            raise ValueError("extra import "+p.name)
    for k,data in files.items():
        if read_source(out/k)!=data:
            raise ValueError("output drift "+k)
    return dict(manifest_sha256=sha(files[MANIFEST]),**json.loads(files[MANIFEST]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("build","check"))
    p.add_argument("parent",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--gdn",type=Path,default=HERE.parent/"gdn_prefill_20261218")
    a=p.parse_args()
    print(json.dumps(deploy(a.parent,a.output,a.gdn,a.action=="build"),sort_keys=True))

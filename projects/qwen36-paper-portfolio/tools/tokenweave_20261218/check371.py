"""S371 single-host TP4 install and hit check. Run from the sealed S224 cwd.

Put this script and the 0.3.0 wheel under the current owner's portable371/.
prepare WHEEL_SHA -> pin, then {plan,dispatch,audit} {32,64} WHEEL_SHA PIN [order].
Only dispatch requests MAIN. No historical timing, accuracy or state verdicts
are produced here. The physical authorization is specific to this experiment.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
import threading
import time
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEALED = ROOT / "tw363"
ORIGINAL = "b235e8e15138b95ff442ad596b43579770a83eb18ee6c8ab2367d2250aec8019"
WHL = HERE / "q38_weave-0.3.0-py3-none-any.whl"
VENV = HERE / "env"
PY = VENV / "bin/python"
SITE = VENV / "lib/python3.12/site-packages"
MANIFEST = HERE / "launch.sha256"
SCRIPT = HERE / "check371.py"
DEFAULT = "0,1,2,3"


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    need(path.is_file() and not path.is_symlink(), "regular file")
    return sha256(path.read_bytes()).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def store(file, data):
    with file.open("xb") as f:
        f.write(data)


def read(path):
    return json.loads(path.read_bytes())


def scope(expected):
    need(HERE.name == "portable371" and sha(WHL) == expected and
         sha(SEALED/"resume363.py") == "bc73a90e2095302ede4f847af32d1ccf2a5fd8f8d4b741cd49c45f6608b5843a",
         "wheel or lease reader")
    sys.path.insert(0, str(SEALED))
    import resume363 as base
    r = base.load()
    window, stamp = base.scope(r, ROOT, ORIGINAL)
    return base, r, window, stamp


def manifest():
    with ZipFile(WHL) as z:
        names = [name for name in z.namelist() if name.endswith((".py", "entry_points.txt", "METADATA"))]
        expected = {"q38_weave/"+x+".py" for x in
                    ("__init__", "pack38", "tw_capture", "tw_lean", "tw_live", "tw_stream", "vtc22", "device")}
        expected.update("q38_weave-0.3.0.dist-info/"+x for x in ("entry_points.txt", "METADATA"))
        need(set(names) == expected and len(names) == len(expected), "wheel members")
        files = {name:sha256(z.read(name)).hexdigest() for name in sorted(names)}
    need(SITE.resolve(strict=True) == SITE and
         all((SITE/name).resolve(strict=True) == SITE/name and sha(SITE/name) == h for name,h in files.items())
         and {str(f.relative_to(SITE)) for f in (SITE/"q38_weave").rglob("*.py")} ==
         {name for name in files if name.endswith(".py")}, "installed files")
    paths = [SCRIPT, WHL, VENV/"pyvenv.cfg", *(SITE/name for name in files)]
    body = "".join(f"{sha(p)}  {p.relative_to(HERE)}\n" for p in paths).encode()
    return body, files


def binding(pin):
    body, files = manifest()
    need(sha(MANIFEST) == pin and MANIFEST.read_bytes() == body, "launch manifest")
    return files


def vendor(t):
    need(t.env["VLLM_PLUGINS"] == t.h.BASE and "PYTHONPATH" not in t.env, "baseline")
    raw = sp.check_output([t.original[0], "-B", "-c",
        "import os,json; print(json.dumps(dict(os.environ)))"], env=t.env, timeout=30)
    env = json.loads(raw)
    env.pop("PYTHONHOME", None)
    # The vendor launcher sets its own framework paths. No plugin path is added.
    need(not any(k.startswith("Q38_WEAVE") for k in env) and "Q38_WAVE" not in env and
         env["ASCEND_RT_VISIBLE_DEVICES"] == DEFAULT and env["VLLM_PLUGINS"] == t.h.BASE and
         all(p and not (Path(p)/"q38_weave").exists()
             for p in env.get("PYTHONPATH", "/").split(os.pathsep)), "vendor environment")
    return env


PROBE = """
from importlib.metadata import entry_points, version
from importlib.util import find_spec
from pathlib import Path
import json,sys
ep, = (e for e in entry_points(group="vllm.general_plugins") if e.name=="q38_weave")
print(json.dumps([sys.prefix,ep.dist.version,ep.value,find_spec("q38_weave").origin,
    version("vllm").split("+")[0],version("vllm-ascend").split("+")[0],str(Path(sys.executable).resolve())]))
"""

# This control is run ONLY under MAIN, in a fresh process, with the exact service
# environment. Device IDs are read through ACL independently of the plugin.
ACL = """
import ctypes as c,json
lib=c.CDLL("libascendcl.so")
def call(n,*a):
    rc=getattr(lib,n)(*a)
    if rc!=0: raise RuntimeError(n+" failed: "+str(rc))
call("aclInit",None)
try:
    count=c.c_uint32(0)
    call("aclrtGetDeviceCount",c.byref(count))
    if count.value!=4: raise ValueError("visible device count")
    ids=[]
    for logical in range(count.value):
        item=c.c_int32(-1)
        call("aclrtGetPhyDevIdByLogicDevId",c.c_int32(logical),c.byref(item))
        ids.append(item.value)
    print("ACL371 "+json.dumps(ids))
finally:
    call("aclFinalize")
"""


def environment(t, order):
    env = vendor(t)
    env.update(VIRTUAL_ENV=str(VENV), PATH=str(VENV/"bin")+":"+env["PATH"],
               VLLM_PLUGINS=t.h.BASE+",q38_weave", ASCEND_RT_VISIBLE_DEVICES=order)
    info = json.loads(sp.check_output([str(PY), "-B", "-c", PROBE], env=env, timeout=45))
    need(info == [str(VENV),"0.3.0","q38_weave:register",str(SITE/"q38_weave/__init__.py"),
                  "0.30.0","0.30.0", str(Path(t.original[1]).with_name("python3.12").resolve(strict=True))], "installed plugin or interpreter")
    return env


def prepare(r):
    need(not VENV.exists() and not MANIFEST.exists(), "installation exists")
    t = r.n.score.context(r.q.D, 32)
    env = vendor(t)
    sp.run([t.original[0], "-B", "-m", "venv", "--without-pip", "--system-site-packages", str(VENV)],
           env=t.env, check=True, timeout=120)
    sp.run([str(PY), "-B", "-m", "pip", "--disable-pip-version-check", "install", "--no-compile",
            "--no-deps", "--no-index", "--ignore-installed", str(WHL)], env=env, check=True,
           stdout=sp.DEVNULL, timeout=120)
    body, files = manifest()
    environment(t, DEFAULT)
    store(MANIFEST, body)
    return dict(pin=sha(MANIFEST), wheel=sha(WHL), files=files, formal=False,
                interpreter=str(PY), interpreter_real=str(PY.resolve(strict=True)), vendor=t.original[0])


def acl_map(env, w):
    lines = sp.check_output([str(PY), "-B", "-c", ACL], env=env, text=True, timeout=90).splitlines()
    ids, = [json.loads(row[7:]) for row in lines if row.startswith("ACL371 ")]
    need(sorted(ids) == sorted(w["physical_npu"]) and len(set(ids)) == 4, "physical authority")
    return ids


def queries(t):
    # Different long suffixes, no warmup or artificial extension. Enough work
    # to mix decode with prefill while retaining the target server profile.
    prompts = [list(p[-16384:]) for p in t.prompts[2:6]]
    need(len(prompts) == 4 and len({tuple(p[:896]) for p in prompts}) == 4 and
         all(len(p)==16384 for p in prompts), "four distinct inputs")
    return [encode(dict(model=t.h.ALIAS, prompt=p, n=1, seed=0, stream=True, temperature=0,
                        min_tokens=16, max_tokens=16, ignore_eos=True, return_token_ids=True,
                        stream_options={"include_usage":True})) for p in prompts]


def parse(raw):
    ended = False
    ids, finish, usage, seen = [], [], [], set()
    for line in raw.splitlines():
        if not line.strip() or line.startswith(b":"):
            continue
        need(not ended and line.startswith(b"data:"), "SSE")
        body = line[5:].strip()
        if body == b"[DONE]":
            ended = True
            continue
        obj = json.loads(body)
        need("error" not in obj and isinstance(obj.get("choices"), list), "server")
        if obj.get("id"):
            seen.add(obj["id"])
        if obj.get("usage"):
            usage.append(obj["usage"])
        for c in obj["choices"]:
            need(c["index"]==0 and not finish, "choice")
            ids.extend(c.get("token_ids") or ())
            if c.get("finish_reason"):
                finish.append(c["finish_reason"])
    need(ended and finish == ["length"] and len(seen)==len(usage)==1 and
         usage[0]["prompt_tokens"]==16384 and usage[0]["completion_tokens"]==len(ids)==16 and
         all(type(x) is int and x>=0 for x in ids), "truncated request")
    return seen.pop()


def logtext(path):
    return "\n".join((path/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))


def starts(path, tmp, k):
    logs = logtext(path)
    lines = re.findall(r"q38_weave 0\.3\.0 max_model_len=(\d+) pid=(\d+) dir=([^\s\x1b]+)", logs)
    need(len(lines)==len(set(pid for _,pid,_ in lines))==4 and
         len(set(folder for _,_,folder in lines))==4, "worker banners")
    folders = {}
    for limit,pid,name in lines:
        folder = Path(name)
        need(int(limit)==k*1024+512 and folder.name=="q38_weave" and
             folder.parent.parent==tmp and folder.parent.name.startswith("q38-weave-"), "default paths")
        folders[int(pid)]=folder.parent.name
    return folders


def exercise(root, tmp, k, port, bodies):
    starts(root,tmp,k)
    client = root/"client"
    client.mkdir(mode=0o700)
    gate = threading.Barrier(len(bodies))

    def request(i):
        conn = HTTPConnection("127.0.0.1", port, timeout=240)
        try:
            gate.wait(timeout=20)
            conn.request("POST","/v1/completions",bodies[i],{"Content-Type":"application/json"})
            res = conn.getresponse()
            raw = res.read()
            store(client/f"{i}.sse",raw)
            need(res.status==200,"HTTP")
            return dict(status=res.status, id=parse(raw), sha256=sha256(raw).hexdigest())
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(request,range(4)))
    store(client/"CLIENT_RESULT.json",encode(results))


def build(t, plan, order, pin, port, tmp, mapping):
    from plan160 import profile
    args=plan["runtime"]["common_server"]["argv_template"].copy()
    args[args.index("--port")+1]=str(port)
    need(args[:4]==t.original[:4] and profile(args,t.k)==plan["runtime"]["common_server"],"native parameters")
    args[0]=str(PY)
    env=environment(t,order)
    env["TMPDIR"]=str(tmp)
    bodies=queries(t)
    spec=dict(argv=args,tmp=str(tmp),launch=pin,profile=t.k,formal=False,wheel=sha(WHL),
              physical_by_logical=mapping,visible=order,plugins=env["VLLM_PLUGINS"],
              inputs=[sha256(b).hexdigest() for b in bodies],base=plan["common"])
    return spec,env,bodies


def run(base,r,w,stamp,t,plan,k,order,pin,label):
    owner=t.h.owner_dir()
    need(owner.parent==ROOT and owner.name.startswith(label+".") and
         r.n.lease.live(t,owner)[0]==stamp and not (owner/"candidate").exists(), "unique MAIN")
    base.remaining(r,w,ROOT,"run")
    root=owner/"candidate"
    root.mkdir(mode=0o700)
    tmp=Path(tempfile.mkdtemp(prefix="qw371-",dir="/tmp"))
    port=t.h.open_port()
    spec,env,bodies=build(t,plan,order,pin,port,tmp,[])
    spec["physical_by_logical"]=acl_map(env,w)
    r.q.save(root/"ENTRY_PLAN.json",spec)
    binding(pin)
    r.q.runner.serve(t,root,spec["argv"],env,port,lambda:exercise(root,tmp,k,port,bodies))
    archived=root/"workers"
    archived.mkdir(mode=0o700)
    for name in starts(root,tmp,k).values():
        folder=tmp/name
        need(folder.resolve(strict=True)==folder and not any(p.is_symlink() for p in folder.rglob("*")), "workers")
        shutil.copytree(folder,archived/name)
    print("PORTABLE_TREE",r.q.runner.tree(root),flush=True)
    return dict(owner=owner.name,formal=False)


def workers(root, k, tmp, mapping, files):
    from ranks173 import verify_steps
    layers = [i for i in range(64) if i%4 != 3]
    rows = {}
    steps = None
    for pid, name in starts(root, tmp, k).items():
        folder = root/"workers"/name
        site = folder/"q38_weave"
        vfile, = (site/"vtc22").iterdir()
        head, bound, *events = map(json.loads, vfile.read_bytes().splitlines())
        i = head["rank"]
        d = head["logical"]
        need(type(i) is int and i in range(4) and i not in rows and type(d) is int and d in range(4)
             and head["event"] == "init" and head["mode"] == "measure" and events
             and vfile.name == f"vtc22-{i}.jsonl" and bound == dict(event="bound",rank=i,layers=layers),
             "worker binding")
        meta, *projections = map(json.loads, (site/f"rank-{i}.jsonl").read_bytes().splitlines())
        need(meta["verify"] is False and meta["buffers"] == 6 and projections, "missing projection")
        receipts = [head,meta]
        loaded = dict(vtc22=head["sha"],tw_live=meta["source"],tw_stream=meta["reference"],
                      tw_capture=meta["capture"],tw_lean=meta["core"])
        resident = folder/"q38_resident38"
        need(resident.exists() == (k == 64), "resident selection")
        if k == 64:
            m = read(resident/f"rank-{i}.json")
            need(m["source"] == loaded["tw_live"] and m["mode"] == "measure" and m["tp"] == 4
                 and m["versions"] == ["0.30.0","0.30.0"] and m["dtype"] == "bfloat16"
                 and m["weights"] == m["exact_roundtrips"] == m["restored_storages_released"] ==
                 m["source_storages_released"] == len(m["proof"]) == 173 and m["checked_aliases"] is True,
                 "resident weights")
            receipts.append(m)
            loaded["pack38"] = m["packer"]
        need(all((v["pid"],v["rank"],v["logical"],v["physical"]) == (pid,i,d,mapping[d]) for v in receipts)
             and all(files[f"q38_weave/{key}.py"] == h for key,h in loaded.items()), "device or source drift")
        current = verify_steps(events,projections,layers,i,mode="measure")
        hits = sum(len(e["hits"]) for e in events)
        need(hits > 0 and (steps is None or steps == current), "no VTC hit or rank disagreement")
        steps = current
        rows[i] = dict(pid=pid,rank=i,logical=d,physical=mapping[d],direct_calls=hits,
                       projection_rows=[p["n"] for p in projections],mixed_events=len(events),
                       resident=173 if k == 64 else 0)
    need(sorted(row["logical"] for row in rows.values()) == list(range(4)), "device coverage")
    return [rows[i] for i in range(4)]


def audit(base,r,w,stamp,t,plan,k,order,pin,label):
    trace = base.terminal(r,ROOT,label,w)
    owner, = ROOT.glob(label+".*")
    need(r.n.lease.closed(t,owner) == stamp, "owner clock")
    r.n.score.qa.closed(owner)
    root = owner/"candidate"
    tree = r.q.runner.tree(root)
    lines = (owner/"stdout.log").read_text().splitlines()
    need([s for s in lines if s.startswith("PORTABLE_TREE")] == ["PORTABLE_TREE "+tree] and
         sha(owner/"stdout.log")+"  stdout.log" in (owner/"SHA256SUMS").read_text().splitlines(), "closure")
    spec = read(root/"ENTRY_PLAN.json")
    tmp = Path(spec["tmp"])
    port = int(spec["argv"][spec["argv"].index("--port")+1])
    ids = spec["physical_by_logical"]
    need(sorted(ids) == sorted(w["physical_npu"]) and re.fullmatch(r"/tmp/qw371-[a-z0-9_]{8}",str(tmp))
         and spec == build(t,plan,order,pin,port,tmp,ids)[0]
         and read(root/"cleanup.json") == dict(pid=read(root/"pid.json")["pid"],server_exit=0), "service")
    results = []
    for i in range(4):
        raw = (root/"client"/f"{i}.sse").read_bytes()
        results.append(dict(status=200,id=parse(raw),sha256=sha256(raw).hexdigest()))
    need(results == read(root/"client/CLIENT_RESULT.json") and len({row["id"] for row in results}) == 4, "HTTP")
    rows = workers(root,k,tmp,ids,binding(pin))
    need(tree == r.q.runner.tree(root), "archive drift")
    report = dict(profile=k,owner=owner.name,scheduler=trace,tree=tree,wheel=sha(WHL),launch=pin,
                  visible=order,physical_by_logical=ids,ranks=rows,requests=4,input_tokens=16384,
                  output_tokens=16,formal=False,numerical_validation=False,interpreter=str(PY),
                  direct_calls=sum(x["direct_calls"] for x in rows),resident=sum(x["resident"] for x in rows))
    dst = HERE/f"q{k}.audit.json"
    if dst.exists():
        need(read(dst)==report,"audit drift")
    else:
        store(dst,encode(report))
    return report


def claim_data(k,expected,pin,order,label,w):
    return dict(profile=k,stage=label,wheel=expected,launch=pin,visible=order,boot=w["boot_id"])


def dispatch(base,r,w,k,expected,pin,order,label):
    state = r.q.D.parent/".main-state"
    base.remaining(r,w,ROOT,"wait")
    need(not list(ROOT.glob(label+".*")) and not list(state.glob("tp4-"+label+".*")), "existing owner")
    claim = claim_data(k,expected,pin,order,label,w)
    ticks = int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
    store(HERE/f"q{k}.claim.json",encode(dict(claim,pid=os.getpid(),ticks=ticks)))
    args = [str(k),expected,pin,order]
    cmd = [sys.executable,"-B",str(r.q.MAIN),"--config",str(ROOT/"YYP_LEASE_CONFIG.json"),
           "--wait-seconds","60","tp4",label,"--","timeout","-k","95s","2540s",
           sys.executable,"-B",str(SCRIPT),"run",*args]
    attempt = 0
    while True:
        base.remaining(r,w,ROOT,"wait")
        if (state/"tp4.json").exists():
            time.sleep(5)
            continue
        info = sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info)) != list("2345"):
            time.sleep(6)
            continue
        binding(pin)
        base.scope(r,ROOT,ORIGINAL)
        base.remaining(r,w,ROOT,"wait")
        need(not list(ROOT.glob(label+".*")), "do not restart after allocation")
        log = HERE/f"q{k}.{attempt}.log"
        with log.open("x") as stream:
            status = sp.run(cmd,stdout=stream,stderr=sp.STDOUT).returncode
        trace = base.receipt(log,state,label)
        action = base.disposition(status,len(list(ROOT.glob(label+".*"))),(trace/"admission.json").is_file())
        if action == "audit":
            return json.loads(sp.check_output([sys.executable,"-B",str(SCRIPT),"audit",*args],
                                              timeout=base.AUDIT_SECONDS))
        need(read(trace/"admission_denied.json")["status"]==75, "ambiguous handoff")
        attempt += 1
        time.sleep(10)


def main(action,*argv):
    if action == "prepare":
        expected, = argv
        base,r,w,stamp = scope(expected)
        return prepare(r)
    need(action in ("plan","dispatch","audit","run") and len(argv) in (3,4), "stage")
    width,expected,pin,*rest = argv
    order = rest[0] if rest else DEFAULT
    need(width in ("32","64") and sorted(order.split(",")) == list("0123"), "profile or order")
    k = int(width)
    base,r,w,stamp = scope(expected)
    label = f"tw-port371-q{k}-"+pin[:9]
    binding(pin)
    import stage160
    t = r.n.score.context(r.q.D,k)
    t.unified = True
    plan = stage160.bound(t,r.q.PLAN)
    need(stage160.requests(t) == plan["request"]["request_hashes"], "archive inputs")
    if action in ("plan","dispatch"):
        spec,_,_ = build(t,plan,order,pin,12345,Path("/tmp/qw371-plan"),[])
        if action == "plan":
            return dict(profile=k,inputs=spec["inputs"],visible=order,launch=pin,wheel=expected,
                        label=label,interpreter=str(PY),interpreter_real=str(PY.resolve(strict=True)),
                        admission_requested=False,formal=False)
        return dispatch(base,r,w,k,expected,pin,order,label)
    claim = read(HERE/f"q{k}.claim.json")
    need(all(claim[x]==v for x,v in claim_data(k,expected,pin,order,label,w).items()), "dispatch claim")
    if action=="audit":
        return audit(base,r,w,stamp,t,plan,k,order,pin,label)
    return run(base,r,w,stamp,t,plan,k,order,pin,label)


if __name__ == "__main__":
    os.umask(0o077)
    print(json.dumps(main(*sys.argv[1:]),sort_keys=True,allow_nan=False))

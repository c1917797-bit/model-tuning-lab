"""S366. Two independent starts of a new, bounded-admission candidate.

Only the original 32-thread client. A1/A2 stay the corresponding frozen
native streams. A stable B1/B2 never certifies equality to independent A.
One MAIN owner per start. No queue control in the measurement client.
"""
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from unittest.mock import patch
from contextlib import contextmanager
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEALED = ROOT/"tw363"
ORIGINAL = "b235e8e15138b95ff442ad596b43579770a83eb18ee6c8ab2367d2250aec8019"
WHL = "q38_weave-0.2.3rc1-py3-none-any.whl"
SHA = "f59c491e343ec1e8ced7b5b32bb59b14de4252b562256b20eea54bcd402c3a70"
PARENT = "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"
S206 = {32:"fe15c4735955e292d0f95063eb22697c121ae466440c30e47d62ca04224bf0e8",
        64:"6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c"}
sys.path.insert(0,str(SEALED))
import resume363 as base
from resume363 import require, digest
from hashlib import sha256


def bind(pin):
    require(digest(HERE/"launch.sha256")==pin and HERE==ROOT/"stable367","location")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=HERE,check=True)
    require(digest(SEALED/"resume363.py")=="bc73a90e2095302ede4f847af32d1ccf2a5fd8f8d4b741cd49c45f6608b5843a",
            "lease reader")
    r=base.load()
    window,stamp=base.scope(r,ROOT,ORIGINAL)
    return r,window,stamp


def payload(t):
    site=HERE/"site"
    wheel=HERE/WHL
    require(digest(wheel)==SHA,"candidate")
    parent=t.d/"tw171-wheel.YYxI0pgH"/"q38_weave-0.2.0-py3-none-any.whl"
    require(digest(parent)==PARENT,"parent")
    with ZipFile(wheel) as z, ZipFile(parent) as old:
        raw={n:z.read(n) for n in z.namelist() if n.endswith(".py")}
        require(len(raw)==8 and set(raw)==set(n for n in old.namelist() if n.endswith(".py")) |
                {"q38_weave/intake.py"},"package")
        for name,data in raw.items():
            if name=="q38_weave/intake.py":
                require(sha256(data).hexdigest()=="3aada61c2a324492be4abcc4225fde6aff8a9510c354bee8ecc6d84efdce99e1","intake")
            elif name.endswith("__init__.py"):
                require(data.replace(b"0.2.3rc1",b"0.2.0").replace(
                    b"    from . import intake\n    intake.register()\n",b"")==old.read(name),"registration")
            else:
                require(data==old.read(name),"numerical change")
        for n in z.namelist():
            if n.endswith(("METADATA","entry_points.txt")):
                raw[n]=z.read(n)
    require(all((site/n).read_bytes()==v for n,v in raw.items()) and
            {str(f.relative_to(site)) for f in site.rglob("*.py")}=={n for n in raw if n.endswith(".py")}
            and not any(p.is_symlink() for p in site.rglob("*")), "site")
    dist,=importlib.metadata.distributions(path=[str(site)])
    ep,=dist.entry_points
    require(dist.version=="0.2.3rc1" and (ep.name,ep.group,ep.value)==
            ("q38_weave","vllm.general_plugins","q38_weave:register"),"entry")
    return {n:sha256(data).hexdigest() for n,data in raw.items()}


def label(k,i,pin):
    require(k in (32,64) and i in (1,2),"diagnostic only")
    return f"tw-stable367-q{k}-b{i}-"+pin[:9]


def prepare(r,k):
    import stage160
    t=r.n.score.context(r.q.D,k)
    t.unified=True
    # Use the frozen input/runtime plan. No historical wheel qualifies this diagnostic.
    plan=stage160.bound(t,r.q.PLAN)
    require(stage160.requests(t)==plan["request"]["request_hashes"],"requests")
    return t,plan,payload(t)


def spec(t,plan,files,path,port,pin,stamp):
    from plan160 import profile
    require(t.env["VLLM_PLUGINS"]==t.h.BASE and "q38_weave" not in t.h.BASE and
            not {"PYTHONPATH","Q38_WEAVE_MODE","Q38_WEAVE_DIR","Q38_WAVE"}.intersection(t.env),"base")
    cfg=plan["runtime"]["common_server"]
    args=cfg["argv_template"].copy()
    args[args.index("--port")+1]=str(port)
    require(profile(args,t.k)==cfg and path.name=="candidate","stock options")
    delta=dict(PYTHONPATH=str(HERE/"site"),VLLM_PLUGINS=t.h.BASE+",q38_weave",
               Q38_WEAVE_MODE="measure",Q38_WEAVE_DIR=str(path/"q38_weave"))
    env=dict(t.env,**delta)
    import score157
    record=dict(intent="bounded-burst",arm="B",profile=t.k,owner=path.parent.name,port=port,
                argv=args,launch=pin,main=stamp,wheel=SHA,hashes=files,plugin_env=delta,
                inputs=plan["request"]["inputs"]["sha256"],base_env=score157.q.sha_env(t.env),
                env=score157.q.sha_env(env),formal=False,profiling=False,diagnostic_only=True)
    return record,env


@contextmanager
def candidate(module, name, files):
    def make(t,p,out,port,token,clock):
        return spec(t,p,files,out,port,token,clock)
    # "spec" is an argument to patch.multiple, not an attribute in **kwargs.
    with patch.multiple(module,HERE=HERE,label=lambda _:name), patch.object(module,"spec",make):
        require(module.spec is make and module.HERE==HERE,"candidate binding")
        yield


def verify_deployment(sample,env):
    require(sample.get("wheel")==SHA and sample.get("intent")=="bounded-burst"
            and sample.get("arm")=="B" and "release" not in sample and
            env.get("PYTHONPATH")==str(HERE/"site") and
            env.get("Q38_WEAVE_MODE")=="measure" and
            env.get("VLLM_PLUGINS","").split(",")[-1]=="q38_weave" and
            sample["plugin_env"]["Q38_WEAVE_DIR"]==env["Q38_WEAVE_DIR"],"stale service")


def frozen(r,k,i):
    report=r.q.E/"tw202-pairs.byqoKWRE"/f"report{k}.json"
    require(digest(report)==S206[k],"formal evidence")
    row=r.read(report)["pairs"][i-1][0]
    root=r.q.owner(f"q{k}-r{i}-a")/"native"
    require(root.parent.name==row["owner"] and row["arm"]=="A" and row["round"]==i and
            row["wheel"] is None and r.q.runner.tree(root)==row["tree"],"native identity")
    return r.n.order174.packets(root,k,row["receipt"])


def audit(r,stamp,t,plan,files,k,i,pin):
    import ranks366, long174
    name=label(k,i,pin)
    with candidate(long174,name,files):
        root,rec=long174.open_run(t,plan,pin,stamp)
    stats,_=r.n.score.readback(t,root,"timing-common")
    proof=ranks366.workers(root,k,files,mode="measure")
    log="\n".join((root/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
    g=t.cap.geometry(log,32*k*1024-stats["apc_hit_tokens"])
    hits,steps=r.n.score.qa.timeline(log,g)
    require(proof["direct_calls"]>0 and proof["projection_rows"]==hits[:1] and hits and
            proof["resident"]==(692 if k==64 else 0) and proof["input_checks"]==proof["output_checks"]==0 and
            proof["mixed_events"]==steps["mixed_steps"]==stats["mixed_steps"],"takeover")
    run=r.n.order174.packets(root,k,stats["client_sha256"])
    old=frozen(r,k,i)
    canonical=sorted(t.h.KEYS[2:],key=dict(zip(t.h.KEYS,map(r.n.tw_wave.content,t.prompts),strict=True)).get)
    report=dict(owner=root.parent.name,tree=r.q.runner.tree(root),client=stats["client_sha256"],
                blocks=r.n.capacity(root,k),profile=k,wheel=SHA,formal=False,independent_native=r.n.order174.compare(old,run),
                worker_pids=proof["pids"],direct_calls=proof["direct_calls"],diagnostic_metrics=stats["metrics"],
                http_matches_expected=run["order"]==canonical,
                full_admission=(root/"server.stdout").read_text(errors="replace").count(
                    "q38_weave bounded full admission 1 size=32")==1)
    if i==2:
        first=r.read(HERE/f"q{k}-b1.json")
        prev=ROOT/first["owner"]/"candidate"
        require(first["owner"].startswith(label(k,1,pin)+".") and prev.parent.parent==ROOT and
                first["tree"]==r.q.runner.tree(prev) and first["wheel"]==SHA,"earlier candidate")
        other=r.n.order174.packets(prev,k,first["client"])
        report["self"]=r.n.outcome(other,run)
    return report


def main(action,k,i,pin):
    r,w,stamp=bind(pin)
    name=label(k,i,pin)
    t,plan,files=prepare(r,k)
    if action=="plan":
        import long174
        with candidate(long174,name,files):
            sample,env=long174.spec(t,plan,HERE/"candidate",12345,pin,stamp)
            verify_deployment(sample,env)
        import ranks366
        require((HERE/"ranks366.py").read_bytes()==(Path.cwd()/"ranks173.py").read_bytes().replace(
                b"q38_weave 0.2.0 ", b"q38_weave 0.2.3rc1 "), "rank version")
        return dict(profile=k,inputs=sample["inputs"],wheel=SHA,formal=False)
    require(action in ("run","audit"),"stage")
    for j in (2,1):
        orig=r.read(SEALED/f"r{j}.audit.json")
        require(orig["round"]==j and orig["audit"]["blocks"]==924 and
                orig["comparison"]["native_capacity_exact"],"resolve natural control first")
    if i==2:
        prev=r.read(HERE/f"q{k}-b1.json")
        require(prev["full_admission"] and prev["http_matches_expected"],"no stable burst")
    if action=="audit":
        trace=base.terminal(r,ROOT,name,w)
        report=audit(r,stamp,t,plan,files,k,i,pin)
        report["scheduler"]=trace
        dst=HERE/f"q{k}-b{i}.json"
        if dst.exists():
            require(r.read(dst)==report,"audit drift")
        else:
            r.q.save(dst,report)
        return report
    import long174
    owner=t.h.owner_dir()
    target,=ROOT.glob(name+".*")
    require(target==owner and not (owner/"candidate").exists(),"unique MAIN")
    base.remaining(r,w,ROOT,"run")
    with candidate(long174,name,files):
        original=long174.runner.serve
        def guarded(ctx,out,argv,env,port,measure):
            entry=r.read(out/"ENTRY_PLAN.json")
            verify_deployment(entry,env)
            require(out==owner/"candidate" and ctx is t and argv==entry["argv"] and
                    (entry,env)==spec(t,plan,files,out,port,pin,stamp),"actual server differs")
            def ready():
                log="\n".join((out/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
                require(log.count("q38_weave 0.2.3rc1 max_model_len=")==4,"loaded worker wheel")
                measure()
            return original(ctx,out,argv,env,port,ready)
        with patch.object(long174.runner,"serve",guarded):
            long174.serve(t,plan,pin,stamp)
    return dict(owner=owner.name,formal=False)


if __name__=="__main__":
    os.umask(0o077)
    act,k,i,pin=sys.argv[1:]
    print(json.dumps(main(act,int(k),int(i),pin),sort_keys=True,allow_nan=False))

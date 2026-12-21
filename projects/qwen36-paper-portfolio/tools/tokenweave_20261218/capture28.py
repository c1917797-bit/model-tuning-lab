"""Independent Q32 native holdout frames for the isolated GateUp layout test.

Run beside obs_entry.py as capture28.py {plan,run,audit} --helpers D/pressure02.
Only MAIN runs run. Supply --owner MAIN_DIR to audit. Private CPU plan/load
use MAIN_DIR/candidate. No measured service throughput is inferred from capture.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent
LIB = Path(os.environ.get("Q38_TW_LIB", HERE.parent/"tw35")).resolve()
if "Q38_TW_LIB" not in os.environ and not LIB.is_dir():
    LIB = HERE
LAYERS = {18:7, 36:6, 49:23, 56:18}
OLD = {17:3, 35:2, 48:19, 55:14}
MATRICES = ("wo","wup","wd","wq")
SOURCES = {
    "tw_frames.py":"e61ab5c2a837bc37bc5b36d28becd503f42d0741c6f76c39726f26eb94b51b29",
    "tw_capture.py":"ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000",
    "tw_inputs.py":"0a54142db04da63b2f0893ebd1adb17246c3b4ab8b4aaf7195cdd9bb89cae9b4",
    "audit_tw.py":"6bca42626fd70bd0552550e22fc177de6f3fb8e4a273e73477eef469ce24b708",
}


def check(ok, label):
    if not ok:
        raise RuntimeError("capture28: "+label)


def pin(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def bind(fn, **changes):
    return FunctionType(fn.__code__,dict(fn.__globals__,**changes),
                        fn.__name__,fn.__defaults__,fn.__closure__)


for name, h in SOURCES.items():
    check(pin(LIB/name)==h, "capture helper "+name)
sys.path.insert(0,str(LIB))
try:
    import tw_inputs as original
    import audit_tw
    import tw_capture
finally:
    sys.path.pop(0)
for mod in (original,audit_tw,tw_capture):
    check(pin(mod.__file__)==SOURCES[mod.__name__+".py"],"shadowed helper")
check(original.LAYERS==OLD and not (set(LAYERS)&set(OLD)) and
      not (set(LAYERS.values())&set(OLD.values())) and
      [original.shapes(1,l)["wq"][0] for l in LAYERS.values()]==[4096,3584]*2,
      "holdout geometry")
PLUGIN = original.PLUGIN


def render():
    raw = (LIB/"tw_frames.py").read_bytes()
    marker = b"STEPS={17:3,35:2,48:19,55:14}"
    check(sha256(raw).hexdigest()==SOURCES["tw_frames.py"] and raw.count(marker)==1,
          "step selector")
    body = raw.replace(marker,b"STEPS="+repr(LAYERS).encode())
    compile(body,"tw_frames.py","exec")
    return body


FILES = {"tw_frames.py":render(),"tw_capture.py":(LIB/"tw_capture.py").read_bytes()}
PINS = {key:sha256(body).hexdigest() for key,body in FILES.items()}


def binding():
    return dict(wrapper=pin(__file__),original=SOURCES,
                selection=[[s,l] for s,l in LAYERS.items()],capture=PINS)


def spec(role,length):
    check((role,length)==("candidate",32768),"service role")
    return dict(plugins=[dict(key=PLUGIN,module="tw_frames",files=list(FILES),
                              env={"Q38_TW_DIR":"$TRACE"})])


def plan(root,hash_rank=None):
    """Reuse the original RAW audit with independent, pinned site and steps."""
    root = Path(root)
    check(root.name=="candidate" and not root.is_symlink(),"candidate path")
    original.private(root/"site")
    hdr = original.read(root/"ENTRY_PLAN.json")
    check(hdr["holdout28"]==binding() and hdr["launcher_sha"]==pin(__file__)
          and hdr["spec"]==spec("candidate",32768) and hdr["plugin_hashes"]==PINS,
          "capture identity")
    for f,h in PINS.items():
        path = root/"site"/f
        check(not path.is_symlink() and pin(path)==h,"deployed capture "+f)
    describe = bind(original.describe,LAYERS=LAYERS)
    # Verify both the generated source above and the active plugin on all ranks.
    frozen = bind(original.plan,LAYERS=LAYERS,describe=describe,HERE=root/"site")
    result = frozen(root,hash_rank)
    check(result["source"]==PINS and len(result["frames"])==4,"frame count")
    for frame in result["frames"]:
        n,step = frame["rows"],frame["step"]
        check(7168<=n<=8064 and n%2==0 and frame["layer"]==LAYERS[step],
              "unsupported holdout height "+str(n))
        for rank,h in enumerate(frame["metadata"]):
            raw = (root/PLUGIN/f"rank-{rank}"/f"{step}.json").read_bytes()
            check(sha256(raw).hexdigest()==h,"metadata drift")
            tensors = json.loads(raw)["tensors"]
            check(all(tensors[k]["fmt"]==2 for k in MATRICES),
                  f"non-ND matrix at step {step}, rank {rank}")
    check(original.identity({k:v for k,v in result.items() if k!="plan_sha"})==result["plan_sha"],
          "holdout pin")
    return result


def load(root,rank,step,metadata_sha=None):
    import torch_npu as npu
    read = bind(original.load,LAYERS=LAYERS,plan=plan)
    data = read(root,rank,step,metadata_sha)
    check(all(npu.get_npu_format(data[k])==2 for k in MATRICES),"loaded matrix format")
    return data


class Bundle:
    def __truediv__(self,key):
        return SimpleNamespace(read_bytes=lambda:FILES[key])


def setup(helpers):
    import obs_entry as base
    check(Path(base.__file__).resolve()==HERE/"obs_entry.py" and
          pin(base.__file__)=="7ecf7ddc0ef0f5e2f128665cd33a0ecab5a0645f556c849dc34a93fbb9371128",
          "service source")
    ctx = base.setup(helpers,32768,None)
    check(helpers.parent==HERE.parent and ctx.scope==helpers.parent.parent and
          LIB==helpers.parent/"tw35" and len(ctx.prompts)==34,"helper scope")
    ctx.mp = SimpleNamespace(stage=bind(ctx.mp.stage,HERE=Bundle()))
    ctx.base = base
    return ctx


def expected(ctx,root,role,port):
    hdr,files = bind(ctx.base.expected,spec=spec,SOURCES=PINS,__file__=__file__)(ctx,root,role,port)
    env = hdr["plugin_env"]
    check(hdr["plugin_hashes"]==PINS and env["VLLM_PLUGINS"]==ctx.h.BASE+","+PLUGIN and
          Path(env["Q38_TW_DIR"])==root/PLUGIN and hdr["simultaneous"],"capture plugin")
    hdr.update(arm="B",holdout28=binding())
    return hdr,files


def audit(ctx,owner):
    check(owner.parent==ctx.scope and owner.name!=ctx.baseline,"owner")
    root = owner/"candidate"
    hdr = original.read(root/"ENTRY_PLAN.json")
    ref,files = expected(ctx,root,"candidate",hdr["port"])
    check(hdr==ref,"capture entry drift")
    ctx.base.q64.check_site(root,files)
    def identity(folder,entry,candidate):
        check(folder==root and entry==ref and candidate,"candidate entry")
        return (32768,entry["argv"],entry["pins"],entry["base_env_sha"])
    service = bind(ctx.base.fc.load,identity=identity)(owner,"B")
    capture = plan(root)
    check(service["info"]["mixed_steps"]==capture["mixed_steps"],"mixed timeline")
    return dict(owner=owner.name,service=service["info"],capture=capture,binding=binding(),
                diagnostic_only=True,model_claim=False,formal=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("--helpers",type=lambda s:Path(s).resolve(strict=True),required=True)
    parser.add_argument("--owner",type=lambda s:Path(s).resolve(strict=True))
    opt = parser.parse_args()
    check(bool(opt.owner)==(opt.action=="audit"),"audit owner")
    ctx = setup(opt.helpers)
    if opt.action=="audit":
        result = audit(ctx,opt.owner)
    else:
        check(ctx.base.q64.sha_env(ctx.env)==ctx.env_sha,"base environment")
        check(shutil.disk_usage(ctx.scope).free>32<<30,"insufficient capture disk")
        if opt.action=="run":
            bind(ctx.base.run,expected=expected)(ctx,"candidate")
            return
        hdr,_ = expected(ctx,Path("/plan/candidate"),"candidate",1)
        result = dict(plan_only=True,simultaneous=True,diagnostic_only=True,
                      holdout28=hdr["holdout28"],plugins=hdr["plugin_env"]["VLLM_PLUGINS"],
                      length=32768,output=512,width=32,base_env_sha=ctx.env_sha)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()

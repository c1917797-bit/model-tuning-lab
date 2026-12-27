"""Install the wheel into a throwaway venv and use vLLM's actual plugin loader."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import venv

PIN="fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93"
BASE="ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model"
PROBE=r"""
from importlib.metadata import entry_points, version
from pathlib import Path
import json, os, sys
from vllm.plugins import load_plugins_by_group, DEFAULT_PLUGINS_GROUP
import torch_npu
from vllm_ascend.worker.worker import NPUWorker
enabled=sys.argv[1]=="enabled"
assert torch_npu.npu.device_count()==1
before=torch_npu.npu.is_initialized()
assert Path.cwd().resolve()==Path(sys.prefix).parent.resolve()
assert not set(("Q38_WEAVE_MODE","Q38_WEAVE_DIR")).intersection(os.environ)
eps=[e for e in entry_points(group=DEFAULT_PLUGINS_GROUP) if e.name=="q38_weave"]
assert len(eps)==1 and eps[0].dist.version=="0.2.1"
assert all(version(dist).split("+")[0]=="0.30.0" for dist in ["vllm","vllm-ascend"])
native=NPUWorker.init_device
plugins=load_plugins_by_group(DEFAULT_PLUGINS_GROUP)
assert ("q38_weave" in plugins)==(enabled or sys.argv[1]=="unset")
assert not getattr(native,"_q38_weave",False)
if enabled:
    register=plugins["q38_weave"]
    mod=sys.modules[register.__module__]
    assert Path(mod.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    assert all(not Path(mod.__file__).resolve().is_relative_to(Path(d).resolve())
               for d in os.getenv("PYTHONPATH","").split(os.pathsep) if d)
    register()
    installed=NPUWorker.init_device
    register()
    assert installed is not native and installed.__wrapped__ is native
    assert installed is NPUWorker.init_device and installed._q38_weave
else:
    if sys.argv[1]=="unset":
        plugins["q38_weave"]()
    else:
        assert "q38_weave" not in sys.modules
    assert NPUWorker.init_device is native
assert before==torch_npu.npu.is_initialized()
print("WHEEL_CHECK "+json.dumps(dict(mode=sys.argv[1], version=eps[0].dist.version,
      python=sys.version.split()[0], initialized_before=before, initialized_after=torch_npu.npu.is_initialized(), enabled=enabled,
      loaded=sorted(plugins), site=str(sys.prefix))))
"""


def main(wheel):
    if hashlib.sha256(wheel.read_bytes()).hexdigest()!=PIN:
        raise ValueError("wheel")
    where=Path.cwd()
    evidence=Path(os.environ["QWEN_RUN_EVIDENCE"])
    if (json.loads((evidence/"physical-mapping.json").read_bytes())!=dict(logical=0,physical=2,visible_count=1)
            or os.environ.get("ASCEND_RT_VISIBLE_DEVICES")!="0"):
        raise ValueError("MAIN physical mapping")
    folder=where/"env"
    if folder.exists():
        raise FileExistsError(folder)
    venv.EnvBuilder(system_site_packages=True,with_pip=False,symlinks=True).create(folder)
    env=os.environ.copy()
    for key in ["PYTHONHOME","Q38_WEAVE_MODE","Q38_WEAVE_DIR","PYTHONOPTIMIZE"]:
        env.pop(key,None)
    python=str(folder/"bin/python")
    sp.run([python,"-B","-m","pip","--disable-pip-version-check","install","--no-index",
            "--no-deps","--no-compile",str(wheel)],env=env,check=True)
    records=[]
    for mode in ("stock","enabled","rollback","unset"):
        e=dict(env,VLLM_PLUGINS=BASE+(",q38_weave" if mode=="enabled" else ""))
        if mode=="unset":
            del e["VLLM_PLUGINS"]
        path=where/(mode+".log")
        with path.open("x") as f:
            sp.run([python,"-B","-c",PROBE,mode],env=e,check=True,stdout=f,stderr=sp.STDOUT)
        row,=[json.loads(line.split("WHEEL_CHECK ",1)[1]) for line in path.read_text().splitlines()
              if line.startswith("WHEEL_CHECK ")]
        if row["site"]!=str(folder):
            raise ValueError("foreign site")
        records.append(row)
    if records[0]["loaded"]!=records[2]["loaded"] or sorted(records[0]["loaded"]+["q38_weave"])!=records[1]["loaded"]:
        raise ValueError("unexpected plugins")
    report=dict(receipts=records,wheel=PIN,formal=False,owner=evidence.name)
    with (where/"report.json").open("x") as f:
        print(json.dumps(report,sort_keys=True),file=f)
    print(json.dumps(report,sort_keys=True))


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(strict=True))

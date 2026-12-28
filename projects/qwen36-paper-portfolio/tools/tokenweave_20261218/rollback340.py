"""Verify the installed entry point in two fresh CPU-only, disabled processes."""
import json
from pathlib import Path
import subprocess as sp
import sys

CODE = r"""
import importlib.metadata as md
from pathlib import Path
import os, sys, json
from hashlib import sha256
assert Path(sys.prefix) == Path.cwd()/"env"
assert ("VLLM_PLUGINS" in os.environ) == (sys.argv[1] == "stock")
entry, = [e for e in md.entry_points(group="vllm.general_plugins") if e.name == "q38_weave"]
assert entry.value == "q38_weave:register" and entry.dist.version == "0.2.0"
def no_framework(name, *args):
    if name == "import" and args[0].split(".")[0] in {"vllm", "vllm_ascend", "torch", "torch_npu"}:
        raise RuntimeError("unexpected framework import")
sys.addaudithook(no_framework)
register = entry.load()
path = Path(sys.modules["q38_weave"].__file__).resolve()
assert path.is_relative_to(Path(sys.prefix).resolve())
pin = sha256(path.read_bytes()).hexdigest()
assert json.loads(Path("report.json").read_bytes())["files"]["q38_weave/__init__.py"] == pin
assert register() is None and register() is None
assert not any(k in sys.modules for k in ("vllm_ascend","vllm","torch","torch_npu","q38_weave.tw_live"))
print(json.dumps(dict(mode=sys.argv[1], version=entry.dist.version, sha=pin, active=False)))
"""


def run(pin):
    import control338 as c
    c.guard(pin)
    t, _ = c.context(32)
    env = json.loads(sp.check_output([t.original[0],"-B","-c",
              "import json,os;print(json.dumps(dict(os.environ)))"],env=t.env,timeout=25))
    assert env["VLLM_PLUGINS"] == t.h.BASE and "q38_weave" not in t.h.BASE
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONOPTIMIZE", None)
    steps = []
    for mode in ("stock", "unset"):
        if mode == "unset":
            del env["VLLM_PLUGINS"]
        steps.append(json.loads(sp.check_output([str(c.PY),"-B","-c",CODE,mode],env=env,timeout=30)))
    return dict(records=steps, job=c.HERE.name, pin=pin, wheel=c.WHEEL, scope="disabled entry point only")


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), sort_keys=True))

"""Import-only test. Do not initialize a device or call register()."""
from hashlib import sha256
from importlib.metadata import distributions
from pathlib import Path
import json
import sys
import os
site=Path(sys.argv[1]).resolve(strict=True)
cfg=json.loads(Path(sys.argv[2]).read_bytes())[sys.argv[3]]
sys.path.insert(0,str(site))
dist,=[d for d in distributions(path=[str(site)]) if d.name=="q38_weave"]
ep,=[ep for ep in dist.entry_points if ep.group=="vllm.general_plugins" and ep.name=="q38_weave"]
if ep.value!="tw_live:register":
    raise ValueError("entry point")
for name,digest in cfg["modules"].items():
    p=site/name
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=digest:
        raise ValueError("changed module")
fn=ep.load()
if (not callable(fn) or fn.__module__!="tw_live"
    or any(Path(sys.modules[n].__file__).resolve()!=site/(n+".py") for n in
           ("tw_live","tw_capture","tw_stream","tw_lean"))):
    raise ValueError("shadowed entry")
print(json.dumps(dict(profile=sys.argv[3],modules=len(cfg["modules"]),hook=ep.value,
                      entry_loaded=True,executed=False)))

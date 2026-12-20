"""Audit the sealed TP4 measurement after only the host postprocessor failed.

Do not reclassify the owner or replace its empty verdict. The hardware
processes finished, then the host lacked NumPy with Python's user site disabled.
"""
from pathlib import Path
import json
import sys
import tree_cross22 as cross
from tree_cross22 import ex, check

STAGE="tw22-cross.EujHlgz2"
PIN="5cebd585a1fa34d95ed7fac779046e894afe470a2df899380877b67d9aaa8308"
POST="efeceb5a8b17a1376810a0da8daf13bd7e7ec59a154f19ae36f8c6dc2ff28937"


def audit(root,stage,post):
    folder=stage/"results"
    check(stage.name==STAGE and not stage.is_symlink() and not folder.is_symlink()
          and ex.read(stage/"exit_code")==1 and ex.read(folder/"true.rc")==0
          and (folder/"verdict.json").read_bytes()==b""
          and ex.sha(stage/"SHA256SUMS")=="648668be6096a83883e5e42debdd48764adcbb73cf67a8909d5f4469c324eabb"
          and ex.sha(stage/"stderr.log")=="2f41e175019e60b09519bfa7e4c748295440f03c2770b33b97cc734acbf18a1a"
          and "ModuleNotFoundError: No module named 'numpy'" in (stage/"stderr.log").read_text(),
          "unidentified owner failure")
    check(ex.sha(post)==POST and not post.is_symlink(),"post receipt")
    cfg,frame,trees=cross.plan(root)
    check(cfg["pin"]==PIN,"unbound plan")
    live=cross.audit(root,folder,PIN)
    check(live==json.loads(post.read_bytes()) and live["config"]==cfg,
          "repeated receipt mismatch")
    # Repeat from all four original outputs and authenticated projection inputs.
    files=[folder/"true"/f"rank-{i}.json" for i in range(4)]
    check([ex.sha(f) for f in files]==live["ranks_sha256"],"changed worker")
    fresh=cross.assess(cfg,[ex.read(f) for f in files],root,frame,trees)
    check(fresh=={k:live[k] for k in fresh},"independent prediction drift")
    return dict(owner=STAGE,owner_exit=1,torchrun_exit=0,post_sha256=POST,
                host_post_failed=True,verified_against_original_inputs=True,
                **fresh)


if __name__=="__main__":
    result=audit(*map(Path,sys.argv[1:]))
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    raise SystemExit(0 if result["passed"] else 2)

"""Reopen S69 under its own bound launch and independently compare focus rows.

The S69 terminal controller and both service owners must be present. No
service, scheduling or output steering occurs here. Run with the original
S69 modules on PYTHONPATH before the S42, S47 and tw19wd utilities.
"""
import json
from pathlib import Path
import sys
import state69 as s
from state69 import check, digest, encoded, private
import focus71


LAUNCH="a413ab917163df8ee318a0e83f748315625352c9e0abbfe0dbbf49caa6b9c936"
OWNERS={"Aobs":("tw69-f1a.DwFzXn27",2178686,703572561),
        "Bobs":("tw69-f1b.rzj14RAU",2181679,703663170)}
NATIVE="5c54ff64717cbfa0db9e3bfcb5e187957f7fe10ab95dc33b912847257e05c88d"


def owner_for(d, role):
    name,pid,ticks=OWNERS[role]
    path=d.parent/name
    proc=(path/"owner.procstat").read_text()
    check(path.resolve(strict=True)==path and int(proc.split()[0])==pid and
          int(proc.rsplit(")",1)[1].split()[19])==ticks and
          (path/"exit_code").read_bytes()==b"0\n", "MAIN identity")
    for ext in ("json","start","evidence","exit"):
        item=s.ROOT/(role+"."+ext)
        check(item.is_file() and not item.is_symlink() and item.stat().st_size>0,
              "unsealed owner")
    return path


def run(d):
    root=s.ROOT
    check(root==d/"tw69-fia.vaTsC2S9" and digest(root/"launch.sha256")==LAUNCH
          and digest(root/"Aobs.json")==NATIVE
          and (root/"relay69/identity").read_text().split()==["2178610","703572373"],
          "source or previous receipt")
    status=(root/"relay69/exit").read_bytes()
    check(status in (b"0\n",b"2\n") and (root/"Bobs.exit").read_bytes()==status,
          "audit not terminal")
    helpers=d/"pressure02"
    ctx,plan=s.pair(helpers)
    check(encoded(plan)==(root/"plan.json").read_bytes(), "plan")
    owners={r:owner_for(d,r) for r in OWNERS}
    observed={}
    def capture(context,owner,role):
        check(owner==owners[role] and role not in observed, "duplicate role")
        opened=s.reopen(context,owner,role)
        observed[role]=opened[4]
        return opened
    result=private(s.audit,reopen=capture)(helpers,ctx,"Bobs",owners["Bobs"])
    check(encoded(result)==(root/"Bobs.json").read_bytes()
          and result["diagnostic_exit"]==int(status),"original audit not reproduced")
    focus=focus71.compare(observed["Aobs"],observed["Bobs"])
    check(focus["original_tap_exact"] is result["boundaries"]["exact"] and
          focus["original_row_exact"] is result["rows"]["exact"], "gate drift")
    return dict(owners={role:owner.name for role,owner in owners.items()},
                manifests={role:digest(owner/"SHA256SUMS") for role,owner in owners.items()},
                audit_sha256=digest(root/"Bobs.json"), diagnostic_exit=int(status),
                formal=False,numerical_gate_passed=False,timing_authorized=False,
                focus=focus)


if __name__=="__main__":
    check(len(sys.argv)==2,"expected D")
    print(json.dumps(run(Path(sys.argv[1]).resolve(strict=True)),sort_keys=True,allow_nan=False))

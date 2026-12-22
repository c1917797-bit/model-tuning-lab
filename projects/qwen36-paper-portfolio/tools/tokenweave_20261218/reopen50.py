"""Read-only, post-release S50 recheck. Keep with coverage43.py and reopen47.py.

Only a complete re-render and a byte-for-byte identical, independent audit can
count as an ordered diagnostic. No output re-injection or timing authorization.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import reopen47 as old
from reopen47 import blob, c, need, sha


J_SHA = "03e92b9acdbcd1422e1abbf2d66eb6944d4275e2b654f718c67a483a6cb19177"
ENTRY = "301531a0a5b82e247d6de985e11385dfc98c33145b7859a55089113997d756c4"


def verdict(x, status):
    gates = x["gates"]
    a, b = x["native_pool"], x["candidate_pool"]
    need(set(gates) == old.ORIGINAL | {"capacity_exact"}
         and all(type(v) is bool for v in gates.values()), "gates")
    need(b == x["binding"]["blocks50"] and not b["log_overrides"]
         and x["native_blocks_override"] == 892 and x["native_pool_changed"] is True
         and a["log_overrides"] and all(n >= 892 and m == 892 for n,m in a["log_overrides"]),
         "pool configuration")
    same = all((p["blocks"],p["per_request"],p["tokens"]) == (892,83,709817)
               for p in (a,b))
    http, state, cache = x["alignment"]["http"], x["state"], x["cache"]
    need(gates["capacity_exact"] is x["capacity_match"] is same
         and gates["layout"] is state["same_layout"] is x["alignment"]["same_layout"]
         and gates["outputs"] is gates["output"] is
             (http["warm_exact"] == 2 and http["measured_exact"] == 32)
         and gates["committed_state"] is state["committed_exact"]
         and gates["all_sampler_rows"] is state["ordered_exact"]
         and gates["cache_exact"] is cache["exact"] and state["committed"] == 17408
         and x["replay_exact"] is all(gates.values()) is (status == 0), "inconsistent gates")
    if status == 0:
        need(state["bonus_exact"] and state["comparable_committed"] == 17408
             and not state["differing_positions"] and cache["prior_depth_exact"]
             and not cache["differences"], "false success")
    return dict(gates=gates, warm=http["warm_exact"], measured=http["measured_exact"],
                state=state,cache=cache,candidate_pool=b,native_pool=a)


def inspect(h, j):
    need(h.name=="tw41-cache.7FXX4Eoi" and j.name=="tw50-pool.BbVXhHoA"
         and h.parent==j.parent and h.is_absolute() and not h.is_symlink() and not j.is_symlink(),
         "stage scope")
    for d, pin in ((h,c.LAUNCH),(j,J_SHA)):
        need(sha(blob(d/"launch.sha256"))==pin,"launch hash")
        c.listing(d,d/"launch.sha256")
    need(sha(blob(j/"blocks50.py"))==ENTRY and sha(blob(Path(c.__file__)))==old.COVERAGE
         and sha(blob(Path(old.__file__)))=="af116576f30f08bdb1c32817015c0f94bd4f1bb459af622735525b9e4664e8fd",
         "source drift")
    relay = j/"relay50"
    need(blob(relay/"identity").split()==[b"2126163",b"702352641"],"relay")
    owner, = j.parent.parent.glob("tw50-r2.*")
    status = int(blob(j/"audit-exit"))
    need(owner.is_dir() and not owner.is_symlink() and int(blob(owner/"exit_code"))==0
         and status in (0,2) and status==int(blob(relay/"exit")),"terminal")
    listing = j/(owner.name+".evidence")
    seal, _ = c.listing(owner,listing,full=True)
    lines=blob(relay/"log").splitlines()
    for path, label in ((listing,str(listing)),(owner/"SHA256SUMS","SHA256SUMS"),
                        (j/"audit.json","audit.json")):
        need((sha(blob(path))+"  "+label).encode() in lines,"missing receipt")
    d = j.parent
    w = d/"tw38-oracle.PYEzbwtI"
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0,1,2,3",
               PYTHONPATH=os.pathsep.join(map(str,(h,w,d/"tw19wd",d/"tw22paper"))))
    env.pop("QWEN_RUN_EVIDENCE",None)

    def verify(cmd, expected):
        args=[sys.executable,"-B",j/"blocks50.py",cmd,"R","--work",w,"--proof",
              w/"tw38-lv-proof.json","--pin",c.PROOF,"--candidate",d.parent/old.B]
        if cmd=="audit":
            args.extend(["--owner",owner])
        proc=subprocess.run(args,cwd=j,env=env,capture_output=True,timeout=400)
        need(proc.returncode==expected and proc.stdout==blob(j/(cmd+".json")), "recompute "+cmd)
        return json.loads(proc.stdout)

    p=verify("plan",0)
    x=verify("audit",status)
    b_owner,b,data=c.phase(h,"tw41-c3","B")
    need(b_owner.name==old.B and data["audit_sha256"]==old.B_AUDIT
         and data["listing_sha256"]==old.B_LIST and b["coverage"] and b["free_admission"]
         and x["source"]==old.B and x["owner"]==owner.name and p["binding"]==x["binding"]
         and p["launcher"]==x["launcher"]==ENTRY
         and x["sources41"]==b["sources41"]==p["sources41"]
         and x["observer"]==b["observer"]==p["observer"]
         and x["prior"]==b["prior"]==p["prior"] and x["candidate_cache"]==b["cache_summary"]
         and x["Bobs"]==b["observed"] and x["Aobs"]==x["observed"] and x["ordered_api_only"]
         and not x["formal"] and not x["formal_performance"] and not x["free_pair"],"binding")
    a=old.arm(x,c.read_traces(owner/"Aobs",x),False)
    right=old.arm(b,data["coverage"],True)
    return dict(old.SCOPE,**verdict(x,status),owner=owner.name,listing=seal,
                audit=sha(blob(j/"audit.json")), R=a,B=right,execution=old.direct(b),
                ordered_diagnostic_passed=status==0 and a["coverage_ok"] and right["coverage_ok"])


if __name__=="__main__":
    result=inspect(Path(sys.argv[1]),Path(sys.argv[2]))
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    raise SystemExit(0 if result["ordered_diagnostic_passed"] else 2)

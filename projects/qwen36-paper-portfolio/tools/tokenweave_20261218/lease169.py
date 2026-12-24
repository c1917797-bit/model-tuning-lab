"""Separate immutable experiment inputs from the approved MAIN owner roots.

No acquisition or renewal. Live admission is still via the scheduler and
run_arm.owner_dir, and requires a separate candidate qualification.
"""
from datetime import datetime
import os
from pathlib import Path
import time

from q64_audit import check, digest, read

WINDOWS={
    "continuation-7d-20261217T090302Z":(
        "abd9435270d13a8f35046dfc0c707db9074b77dbf9694a5a84ce16e76757c482",
        "92da534a0800d4d5e6c5dcfc5897ff5dfda55f3e631525ff9af193ceaecdd3ab"),
    "continuation-48h-20261224T090302Z.xcQBvQAK":(
        "84e8219db11a5eb2b770e11da89266a96514b332edf1eb4e176170967ca1266c",
        "302140da5ea354ca583e4d850fea9c845845e26a5ddbc5bacf8ec650899728fb"),
}


def bound(archive,root):
    check(archive.resolve(strict=True)==archive and root.resolve(strict=True)==root
          and root.parent==archive.parent and root.name in WINDOWS,"MAIN root")
    wh,ch=WINDOWS[root.name]
    config=root/"YYP_LEASE_CONFIG.json"
    clock=root/"window.json"
    check(not config.is_symlink() and digest(config)==ch and
          not clock.is_symlink() and digest(clock)==wh,"MAIN files")
    c=read(config)
    w=read(clock)
    check(w["target"]=="yyp/ma" and w["physical_npu"]==[2,3,4,5] and
          w["logical_npu"]==[0,1,2,3] and w["exclusive"] is True and
          c["scheduler_state"]==str(archive/".main-state") and
          c["native_group_lock"]=="/home/chicaihong/ascend/.qwen36-npu-2-5.lock","MAIN mapping")
    for role in ("tp4_owner","window"):
        ref=c[role]
        p=Path(ref["path"])
        check(p.parent==root and p.resolve(strict=True)==p and digest(p)==ref["sha256"]
              and p.stat().st_size==ref["bytes"],"owner file")
    check(Path(c["window"]["path"])==clock and c["window"]["sha256"]==wh,"clock binding")
    return w,dict(window=wh,config=ch)


def when(s):
    z=datetime.fromisoformat(s.strip())
    check(z.tzinfo is not None,"unspecified timezone")
    return z.timestamp()


def remaining(w,boot,utc,boot_id,uid):
    check(boot_id==w["boot_id"] and uid==w["uid"] and
          utc>=when(w["utc_start"]) and boot>=w["boottime_start_seconds"],"not started")
    left=min(w["boottime_stop_seconds"]-boot,when(w["utc_stop"])-utc)
    check(left>0,"expired")
    return left


def live(t,owner):
    check(owner==t.h.owner_dir() and owner.resolve(strict=True)==owner,"MAIN identity")
    w,stamp=bound(t.d.parent,owner.parent)
    boot=time.clock_gettime(time.CLOCK_BOOTTIME)
    left=remaining(w,boot,time.time(),Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                   os.getuid())
    return stamp,boot,left


def closed(t,owner):
    # The caller also checks the entire MAIN manifest and return code.
    w,stamp=bound(t.d.parent,owner.parent)
    lines=(owner/"SHA256SUMS").read_text().splitlines()
    stamps=[]
    for name in ("started_target_clock","ended_target_clock"):
        p=owner/name
        check(not p.is_symlink() and lines.count(digest(p)+"  "+name)==1,"unbound time")
        stamps.append(when(p.read_text()))
    check(when(w["utc_start"])<=stamps[0]<stamps[1]<=when(w["utc_stop"]),"owner outside window")
    return stamp

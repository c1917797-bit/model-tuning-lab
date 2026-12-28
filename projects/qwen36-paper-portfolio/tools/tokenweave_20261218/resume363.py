"""One pre-authorized MAIN stage for a missing 0.2.0 Q64 natural-pool control.

Never writes a lease. Run in the sealed S224 tools directory. Only the two
small scripts and a separately initialized window belong in the new root.
The archive remains read-only. 'verify' and 'audit' never dispatch jobs.
"""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
import time
from unittest.mock import patch


ARCHIVE = "1d817ce22478d1800fa16d537f58962337f8b423c4669e8267b99ba802d80c2d"
READER = "c0b6c2c43cdefd419af4b1b7fed7cfbd66b078d6484d072567757b9b99d92d5d"
MAIN = "58d9b7e0f927a409ac5b12d5b5c6e233b68294adaa60cd0076bf963e8c2a1596"
PLANS = {2:"e4a56232f46be8127d8172626b427ab52cb532c083068dd85eab59b9b3226539",
         1:"be07fefcd4ae8be3d26c8964a406b9d5cab1da275f9d8c2a341ae24a164fb5f5",
         3:"2a3b9bfa6f2515bfc987821ec94b05f7c0cb3f5eb437a9b8654a2710d8c719d9"}
HERE = Path(__file__).resolve().parent
AUDIT_SECONDS = 420


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def budget(seconds, stage):
    require(stage in ("wait","run") and type(seconds) in (float,int) and math.isfinite(seconds)
            and seconds > (2850 if stage=="wait" else 2750), "insufficient Q64 budget")
    return int(seconds)


def select_round(i):
    require(type(i) is int and i in (2,1), "only R2 and R1")
    return f"tw-natural363-r{i}"


def disposition(rc, owners, admitted):
    require(type(rc) is int and type(owners) is int and type(admitted) is bool, "receipt fields")
    if (rc,owners,admitted)==(75,0,False):
        return "retry"
    require((rc,owners,admitted)==(0,1,True), "terminal or uncertain, do not restart")
    return "audit"


def digest(path):
    require(path.is_file() and not path.is_symlink(), "regular evidence")
    return sha256(path.read_bytes()).hexdigest()


def load():
    src = Path.cwd()
    require(src.name=="tw202-pairs.pool224.acwT9HP5" and digest(src/"launch.sha256")==ARCHIVE
            and digest(HERE/"natural361.py")==READER, "historical stack")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],check=True)
    sys.path.insert(0,str(src))
    import natural361 as r
    require(Path(r.__file__).resolve()==HERE/"natural361.py" and r.p.HERE==src
            and r.n.diag.LIMIT[64]==2450, "source or runtime budget")
    return r


def request(r,i):
    proof = r.q.E/"tw361-natural.8Nmf2E78"/f"r{i}.json"
    require(digest(proof)==PLANS[i], "natural plan")
    return r.read(proof)


def scope(r, root, pin):
    """The manifest is supplied externally after a new authorized window exists."""
    q = r.q
    require(root.resolve(strict=True)==root and root.parent==q.E.parent and root!=q.E
            and HERE==root/"tw363" and digest(q.MAIN)==MAIN, "new root or MAIN")
    files = ("window.json","YYP_LEASE_CONFIG.json","tw363/natural361.py","tw363/resume363.py")
    hashes = [digest(root/path) for path in files]
    manifest = "".join(f"{h}  {path}\n" for h,path in zip(hashes,files))
    require(digest(HERE/"launch.sha256")==pin==sha256(manifest.encode()).hexdigest(),
            "clock, config or code changed")
    old = r.read(q.E/"window.json")
    lease = r.n.lease
    pins = tuple(hashes[:2])
    require(lease.WINDOWS.get(root.name,pins)==pins, "conflicting lease")
    lease.WINDOWS[root.name] = pins
    window, stamp = lease.bound(q.D.parent,root)
    require(lease.when(window["utc_start"])>=lease.when(old["utc_stop"]) and
            window["boottime_stop_seconds"]>window["boottime_start_seconds"], "historical clock")
    return window,stamp


def remaining(r,window,root,stage):
    left = r.n.lease.remaining(window,time.clock_gettime(time.CLOCK_BOOTTIME),time.time(),
                               Path("/proc/sys/kernel/random/boot_id").read_text().strip(),os.getuid())
    require(shutil.disk_usage(root).free>10*1024**3, "output space")
    return budget(left-AUDIT_SECONDS,stage)


def result(r,i,parts,folder,label,pin,stamp):
    t,plan,a,s,old,c = parts
    n,p = r.n,r.p
    owner, = folder.parent.glob(label+".*")
    require(owner.resolve(strict=True)==owner and r.read(owner/"exit_code")==0, "owner")
    with patch.multiple(n,HERE=folder,label=lambda k:label,entry=p.entry,capacity=p.capacity):
        rec = n.audit(t,plan,pin,stamp,s)
    path = owner/"native"
    order = rec["order"]
    require(rec["owner"]==owner.name and order["verified_native_enqueues"]==34 and
            order["measured_waves"]==[32] and order["all_queued_in_dispatch_order"] and
            order["complete_single_wave"] and rec["blocks"]==924 and
            r.binding(old,r.read(path/"ENTRY_PLAN.json"))==request(r,i)["plan"], "D identity")
    d = n.order174.packets(path,64,rec["client"])
    compared = r.classify(a,s[3],c,d)
    return dict(round=i,audit=rec,comparison=compared,formal=False,free_lossless=False)


def terminal(r,root,label,window):
    state = r.q.D.parent/".main-state"
    trace, = [p for p in state.glob("tp4-"+label+".*") if (p/"admission.json").is_file()]
    admission = r.read(trace/"admission.json")
    close = r.read(trace/"native_exit.json")
    require(admission["mode"]=="tp4" and admission["boot_id"]==window["boot_id"] and
            window["boottime_start_seconds"]<=admission["at_boottime"]<
            close["target_boottime"]<=window["boottime_stop_seconds"], "MAIN clock")
    disposition(close["status"],len(list(root.glob(label+".*"))),True)
    return trace.name


def verify(r,i):
    """Exercise all data bindings. R3 only audits an old, closed MAIN owner."""
    if i!=3:
        select_round(i)
    p = r.p
    parts = r.observed(i)
    t,plan,_,s,old,_ = parts
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp).resolve()/"native"
        path.mkdir()
        spec,_ = p.entry(t,plan,path,old["port"],"offline",{},(*s[:3],None,None),True)
        require(r.binding(old,spec)==request(r,i)["plan"], "preflight")
    if i!=3:
        return dict(round=i,order=spec["order_hash"],ready_for_authorization=True,executed=False)
    window,stamp = r.n.lease.bound(t.d.parent,p.HERE.parent)
    label = "tw-"+p.KEY
    trace = terminal(r,p.HERE.parent,label,window)
    full = result(r,i,parts,p.HERE,label,ARCHIVE,stamp)
    require(full["comparison"]==request(r,3)["observed_at_924"], "positive control")
    return dict(round=3,original_trace=trace,comparison=full["comparison"],executed=False)


def receipt(log,state,label):
    trace, = [Path(line.split("=",1)[1]) for line in log.read_text(errors="replace").splitlines()
              if line.startswith("scheduler_evidence=")]
    require(trace.parent==state and trace.resolve(strict=True)==trace and
            trace.name.startswith("tp4-"+label+"."), "unknown MAIN receipt")
    return trace


def previous_attempts(r,i,state,label):
    """A missing response is never proof of rejection."""
    count = len(list(HERE.glob(f"r{i}.*.claim.json")))
    for j in range(count):
        c = r.read(HERE/f"r{i}.{j}.claim.json")
        require(c["round"]==i and c["stage"]==label and type(c["pid"]) is int,"previous attempt")
        try:
            stat = Path(f"/proc/{c['pid']}/stat").read_text()
        except FileNotFoundError:
            pass
        else:
            require(int(stat.rsplit(")",1)[1].split()[19])!=c["ticks"],"still active")
        log = HERE/f"r{i}.{j}.log"
        if log.exists():
            path = receipt(log,state,label)
            require(not (path/"admission.json").exists() and
                    r.read(path/"admission_denied.json")["status"]==75,"uncertain old dispatch")
    return count


def prerequisites(root,i):
    def owners(j):
        return list(root.parent.glob("*/"+select_round(j)+"-*.*"))
    require(not owners(i), "existing owner")
    if i==1:
        second, = owners(2)
        folder = second.parent/"tw363"
        require(folder.resolve(strict=True)==folder and digest(folder/"resume363.py")==digest(HERE/"resume363.py")
                and digest(folder/"natural361.py")==READER, "R2 code")
        pin = digest(folder/"launch.sha256")
        # Re-read the earlier closed stage in its own Python process and window.
        cmd = [sys.executable,"-B",str(folder/"resume363.py"),"audit","2",pin]
        prior = json.loads(sp.check_output(cmd,timeout=AUDIT_SECONDS))
        require(prior["round"]==2 and prior["audit"]["owner"]==second.name,"R2 evidence")


def dispatch(r,i,pin,window,label):
    root, q = HERE.parent,r.q
    name = f"r{i}"
    remaining(r,window,root,"wait")
    prerequisites(root,i)
    verify(r,i)
    require(not list(root.glob(label+".*")), "existing owner")
    claim = dict(round=i,stage=label,launch=pin,pid=os.getpid(),boot=window["boot_id"],
                 ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]))
    state = q.D.parent/".main-state"
    cmd = [sys.executable,"-B",str(q.MAIN),"--config",str(root/"YYP_LEASE_CONFIG.json"),
           "--wait-seconds","60","tp4",label,"--","timeout","-k","95s","2540s",
           sys.executable,"-B",str(HERE/"resume363.py"),"run",str(i),pin]
    attempt = previous_attempts(r,i,state,label)
    while True:
        remaining(r,window,root,"wait")
        if (state/"tp4.json").exists():
            time.sleep(4)
            continue
        info = sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
            time.sleep(5)
            continue
        scope(r,root,pin)
        remaining(r,window,root,"wait")
        require(not list(root.glob(label+".*")), "do not restart after allocation")
        q.save(HERE/f"{name}.{attempt}.claim.json",claim)
        log = HERE/f"{name}.{attempt}.log"
        with log.open("x") as stream:
            rc = sp.run(cmd,stdout=stream,stderr=sp.STDOUT).returncode
        trace = receipt(log,state,label)
        action = disposition(rc,len(list(root.glob(label+".*"))),(trace/"admission.json").is_file())
        if action=="audit":
            return
        require(r.read(trace/"admission_denied.json")["status"]==75, "ambiguous handoff")
        attempt += 1
        time.sleep(8)


def main(action,i,pin=None):
    if action=="verify":
        require(pin is None,"offline only")
        return verify(load(),i)
    require(action in ("dispatch","run","audit") and pin and re.fullmatch("[0-9a-f]{64}",pin),
            "stage or binding")
    label = select_round(i)+"-"+pin[:10]
    r = load()
    root = HERE.parent
    window,stamp = scope(r,root,pin)
    if action=="dispatch":
        dispatch(r,i,pin,window,label)
        cmd = [sys.executable,"-B",str(HERE/"resume363.py"),"audit",str(i),pin]
        return json.loads(sp.check_output(cmd,timeout=AUDIT_SECONDS))
    attempt = len(list(HERE.glob(f"r{i}.*.claim.json")))-1
    claim = r.read(HERE/f"r{i}.{attempt}.claim.json")
    require(claim["round"]==i and claim["launch"]==pin and claim["stage"]==label
            and claim["boot"]==window["boot_id"],"claim")
    if action=="audit":
        trace = terminal(r,root,label,window)
        report = result(r,i,r.observed(i),HERE,label,pin,stamp)
        report["scheduler"] = trace
        path = HERE/f"r{i}.audit.json"
        if path.exists():
            require(r.read(path)==report, "audit drift")
        else:
            r.q.save(path,report)
        return report
    remaining(r,window,root,"run")
    t,plan,_,s,_,_ = r.observed(i)
    owner = t.h.owner_dir()
    target, = root.glob(label+".*")
    require(owner==target and not (owner/"native").exists(), "unique active owner")
    scope(r,root,pin)
    remaining(r,window,root,"run")
    with patch.multiple(r.n,HERE=HERE,label=lambda k:label,entry=r.p.entry,capacity=r.p.capacity):
        r.n.serve(t,plan,pin,stamp,(*s[:3],None,None))
    return dict(round=i,owner=owner.name,formal=False)


if __name__=="__main__":
    os.umask(0o077)
    act,rnd,*pin = sys.argv[1:]
    print(json.dumps(main(act,int(rnd),*pin),sort_keys=True,allow_nan=False))

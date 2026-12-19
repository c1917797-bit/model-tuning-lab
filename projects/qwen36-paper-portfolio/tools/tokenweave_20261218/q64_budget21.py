"""Separate, verify-only Q64 collector budget. Run outside a sealed ALT/GDN deployment."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace

CAP = "bb59ac2d69953b766ba598706f0b8595eddafbdcb4d76b8481e91e210b6ffd7b"
MP = "72a7e1d54dc00076aa1e3f2f1a02c0ee5e19c804942367c532de3c10165ccfca"
# Only these exact launcher + auditor ABIs. A later deployment with the same
# ABI must still supply its own independently generated manifest digest.
ABI = {
    "35d185409e9f6be50a96a272920d1f9893d569c0eecca377563be60a47b29018":
        ("1f509c0e3492a06661448ed6843ba5e44f72e5f5b626d9e44bbbd4e91ca79360",
         "df9b2b522a3a8e63cddffa0005de18be94a32e666773658791d739c07745438a"),
    "7d97d1d2859a240ce337239a12cb6ea8f1b414bff8e8c6f3d3057ecf60eee766":
        ("120198ff5502ed344899f7ed01bb1f8e6aae710d0e720cde406d1d97d9a881c1",
         "755a76b385210269d5cb4621644d9d27f9c51181c4381a3bad496e29376f21a9"),
}
STAGE, COLLECT = 2850, 2250
RECEIPT = "Q64_VERIFY_BUDGET.json"
OLD = b'''    stage_seconds = 2100 if mode=="verify" else 1710
    until = min(time.clock_gettime(time.CLOCK_BOOTTIME)+stage_seconds,
                read(ctx.scope/"window.json")["boottime_stop_seconds"]-100)'''
NEW = b'''    until = _budget.begin(ctx,root,plan,mode,proof)'''


def check(ok,why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def raw(path):
    check(not path.is_symlink() and path.is_file(), "not a regular file: "+str(path))
    return path.read_bytes()


def pin(path):
    return sha(raw(path))


def payload(deploy,manifest,helpers):
    check(not deploy.is_symlink() and deploy.is_dir(), "deployment")
    data = raw(deploy/"LEAN_VARIANT.json")
    check(sha(data)==manifest, "deployment manifest")
    files = json.loads(data)["files"]
    check(files["mp_run.py"]==MP and files["q64_audit.py"] in ABI.get(files["q64_live.py"],()),
          "unrecognized launcher or auditor ABI")
    for name,digest in files.items():
        check(name==Path(name).name and pin(deploy/name)==digest, "deployment drift "+name)
    for p in deploy.iterdir():
        check(p.is_file() and not p.is_symlink() and (p.name in files or p.suffix not in
              (".py",".sh",".pyc",".pyd",".so",".pth",".zip")), "unexpected import "+p.name)
    cap = raw(helpers/"capacity_q64.py")
    check(sha(cap)==CAP and cap.count(b"deadline = wire.Deadline(until, 1500)")==1,
          "changed CAP or collector deadline")
    original = raw(deploy/"q64_live.py")
    check(sha(original)==files["q64_live.py"] and original.count(OLD)==1, "ambiguous stage")
    variant = original.replace(OLD,NEW)
    identity = dict(schema="q64.verify.budget21.v1", manifest_sha256=manifest,
                    wrapper_sha256=pin(Path(__file__)), effective_source_sha256=sha(variant),
                    original_source_sha256=sha(original), auditor_sha256=files["q64_audit.py"],
                    cap_sha256=CAP, mp_sha256=MP, stage_seconds=STAGE, collect_seconds=COLLECT,
                    original_stage_seconds=2100, original_collect_seconds=1500)
    return original,variant,identity


def clock():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def window(scope,plan):
    data = raw(scope/"window.json")
    doc = json.loads(data)
    check(sha(data)==plan["window_sha"] and doc["physical_npu"]==[2,3,4,5]
          and math.isfinite(doc["boottime_stop_seconds"]), "window drift")
    return doc


def replay(root,identity,scope):
    data = raw(root/"ENTRY_PLAN.json")
    plan = json.loads(data)
    doc = window(scope,plan)
    rec = json.loads(raw(root/RECEIPT))
    check(plan["arm"]=="B" and plan["formal_comparison"] is False and plan["verification"] is None
          and plan["launcher_sha"]==identity["original_source_sha256"]
          and plan["auditor_sha"]==identity["auditor_sha256"] and plan["mp_sha"]==MP
          and plan["pins"]["launcher"]==CAP and plan["simultaneous"] is True
          and plan["spec"]["plugins"][0]["env"]["Q38_WEAVE_MODE"]=="verify", "not a verify plan")
    keys = ("start","until","ready","remaining")
    timing = {k:rec[k] for k in keys}
    check(rec==dict(source=identity,owner=root.parent.name,plan_sha256=sha(data),
                    window_sha256=plan["window_sha"],**timing), "budget receipt drift")
    start,until,ready,remaining = (timing[k] for k in keys)
    check(all(type(t) in (float,int) and math.isfinite(t) for t in timing.values())
          and 0<start<=ready<until and until==min(start+STAGE,doc["boottime_stop_seconds"]-100)
          and 0<remaining<=min(COLLECT,until-ready-180)+0.01, "budget outside the lease")
    return rec


class VerifyBudget:
    """Replace the collector deadline argument only. All requests use the original transport."""
    def __init__(self,source):
        self.source = source
        self.started = self.called = False

    def begin(self,ctx,root,plan,mode,proof):
        check(not self.started and mode=="verify" and proof is None and
              root.parent.parent==ctx.scope and root.name=="candidate", "verify only, once")
        self.started = True
        self.scope,self.root = ctx.scope,root
        data = raw(root/"ENTRY_PLAN.json")
        check(json.loads(data)==plan, "written plan drift")
        self.plan_sha = sha(data)
        self.plan = plan
        doc = window(self.scope,plan)
        check(doc["boot_id"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip()
              and doc["uid"]==os.getuid(), "wrong boot or UID")
        self.start = clock()
        self.until = min(self.start+STAGE,doc["boottime_stop_seconds"]-100)
        check(self.until>self.start+180, "no remaining client time")
        # Only the shallow, run-local context is modified after original staging.
        self.wire = ctx.wire
        ctx.wire = SimpleNamespace(Deadline=self.deadline,request_case=self.wire.request_case)
        return self.until

    def deadline(self,until,limit):
        check(self.started and not self.called and until==self.until and limit==1500,
              "unexpected CAP call")
        self.called = True
        window(self.scope,self.plan)
        ready = clock()
        check(self.start<=ready<until-180,"service ready too late")
        value = self.wire.Deadline(until,COLLECT)
        remaining = value.remaining()
        check(0<remaining<=min(COLLECT,until-ready-180)+0.01, "unbounded transport deadline")
        receipt = dict(source=self.source,owner=self.root.parent.name,plan_sha256=self.plan_sha,
                       window_sha256=self.plan["window_sha"],start=self.start,until=until,
                       ready=ready,remaining=remaining)
        with (self.root/RECEIPT).open("x",encoding="utf-8") as f:
            print(json.dumps(receipt,sort_keys=True,allow_nan=False),file=f)
        replay(self.root,self.source,self.scope)
        return value


def launcher(deploy,source,budget):
    # The verified code retains its real path for HERE and the old plan
    # hashes. The effective source digest is independently bound in RECEIPT.
    check("q64_audit" not in sys.modules,"preloaded auditor")
    sys.path.insert(0,str(deploy))
    live = ModuleType("q64_budget21_live")
    live.__file__ = str(deploy/"q64_live.py")
    live._budget = budget
    exec(compile(source,live.__file__,"exec"),live.__dict__)
    check(Path(live.audit.__file__).resolve()==deploy/"q64_audit.py" and
          live.MP==MP and live.CAP==CAP, "launcher imports")
    return live


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("--deploy",type=Path,required=True)
    parser.add_argument("--manifest-sha256",required=True)
    parser.add_argument("--mode",choices=("verify",),required=True)
    parser.add_argument("--helpers",type=Path,required=True)
    parser.add_argument("--frozen",type=Path,required=True)
    parser.add_argument("--lists",type=Path,required=True)
    parser.add_argument("--owner",type=Path)
    parser.add_argument("--legacy",action="store_true",help="audit a pre-wrapper owner without a receipt")
    a = parser.parse_args()
    check((a.action=="audit")==bool(a.owner) and (not a.legacy or a.action=="audit"),
          "unexpected owner or legacy flag")
    helpers = a.helpers.resolve(strict=True)
    old,new,identity = payload(a.deploy,a.manifest_sha256,helpers)
    budget = VerifyBudget(identity)
    live = launcher(a.deploy.resolve(strict=True),new if a.action=="run" else old,budget)
    ctx = live.setup(helpers,a.frozen.resolve(strict=True))
    if a.action=="run":
        live.start(SimpleNamespace(**vars(ctx)),"verify",None)
        check(budget.called,"collector was not invoked")
        replay(budget.root,identity,ctx.scope)
        return
    if a.action=="plan":
        plan,_ = live.expected(ctx,Path("/plan/candidate"),"verify",1,None)
        result = dict(plan_only=True,authorized_run=False,mode="verify",verification=None,
                      plugin_hashes=plan["plugin_hashes"],prompts_sha=live.audit.FROZEN,
                      native=ctx.a,caller_env_matches_A=live.sha_env(ctx.env)==ctx.env_sha,
                      proposed_verify_budget=identity)
    else:
        result = live.reopen(ctx,a.owner,"verify",None,a.lists)
        root = a.owner.resolve(strict=True)/"candidate"
        if a.legacy:
            check(not (root/RECEIPT).exists() and not (root/RECEIPT).is_symlink(),
                  "budgeted owner cannot be labeled legacy")
            result["verify_budget"] = dict(legacy=True,actual_deadline_unproven=True,
                original_source_sha256=sha(old),manifest_sha256=a.manifest_sha256,
                plan_sha256=pin(root/"ENTRY_PLAN.json"))
        else:
            result["verify_budget"] = replay(root,identity,ctx.scope)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if a.action=="audit" and result["exact_streams"]!=34:
        raise SystemExit(2)


if __name__=="__main__":
    main()

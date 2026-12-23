"""S97. S62 B with unmodified target writes, one bounded GDN and attention observer.
Reuse the sealed S60 A control and its strict transition checks. Never time a
formal pair with this observer. In particular do not reuse sampling steps for A.
"""
from pathlib import Path
import sys
import inspect
import state62 as p
from state62 import s,f,check,private,encoded,digest
import observe97

HOME=Path(__file__).resolve().parent
RUNTIME={"ops/gdn.py":"5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed",
         "ops/gdn_attn_builder.py":"66c1475836292660b6502cfcfc08f8a0dcd3e25f4941dcec11d6db0baa96987a",
         "device/device_op.py":"f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9"}


def plan(helpers):
    check(HOME==p.HOME and digest(p.__file__)=="ca03aa0b025e892aa7fa3093460a01460d5a5799ed657f75bded61f61815db38"
          and digest(p.depth62.__file__)=="2f0323b4e992e3d9a64c8faf2d5dee7dc4066203c072a7e22a79acdb79d80d50",
          "S62 binding")
    orig,doc,a,left=p.plan(helpers)
    src=Path(p.os.environ["Q38_S62_ASCEND"])
    for name,pin in RUNTIME.items():
        check(digest(src/name)==pin,"GDN changes")
    check(digest(HOME/"tap69.py")=="635c7f3b9ef483498d0e9b968b8198eb00c2e86220547261bc544efe68434cdf"
          and digest(src/"attention/attention_v1.py")=="bea4e410f797557e29cedbb495024147606e74b0e056d725194760ca69296eba",
          "attention changes")
    before,_=s.expected(orig,Path("/plan/Bobs"),"Bobs",1)
    old=orig.mp.stage.__globals__["HERE"]
    native=(old/"tw_observe.py").read_bytes()
    base=(s.ROOT/"cache41_probe.py").read_bytes()
    check(native.endswith(base) and s.sha(native)==orig.rendered["tw_observe.py"],"S60 observer")
    live=native[:-len(base)]+observe97.render(base)
    compile(live,"<live97>","exec")
    class Site:
        def __truediv__(self,key):
            if key=="tw_observe.py":
                return f.NS(read_bytes=lambda:live)
            return old/key
    orig.mp=f.NS(stage=private(orig.mp.stage,HERE=Site()))
    orig.rendered=dict(orig.rendered,**{"tw_observe.py":s.sha(live)})
    pins={name:digest(HOME/name) for name in ("observe97.py","state97.py","tap69.py")}
    orig.sources42=dict(orig.sources42,**pins)
    after,_=s.expected(orig,Path("/plan/Bobs"),"Bobs",1)
    check(after["plugin_hashes"]==dict(before["plugin_hashes"],**{"tw_observe.py":s.sha(live)})
          and all(after[k]==before[k] for k in ("argv","plugin_env","ingress41"))
          and after["simultaneous"] is True,"only observer allowed")
    doc.update(stage="S97",added=pins,source97=RUNTIME,before_sha=s.sha(native),
               rendered_sha=s.sha(live),full_plan=s.sha(encoded(after)))
    return orig,doc,a,left


def specialize(fn,sub,value,**args):
    code=inspect.getsource(fn)
    check(code.count(sub)==1,"source anchor")
    ns=dict(fn.__globals__,**args)
    exec(compile(code.replace(sub,value),"<S97-read-only>","exec"),ns)
    return ns[fn.__name__]


def audit(ctx,doc,a,left,owner):
    import types
    c=p.cache41
    base=(s.ROOT/"cache41_probe.py").read_bytes()
    root=owner/"Bobs"
    native=(owner.parent/p.NATIVE/"Aobs/site/tw_observe.py").read_bytes()
    src=native[:-len(base)]+observe97.render(base)
    before,after=doc["before_sha"],doc["rendered_sha"]
    check(before=="47368c54d09751019c5d0403e67aefa00c29a81932640ad521369c44cda3708e"
          and s.sha(native)==before and native.endswith(base) and s.sha(src)==after
          and (root/"site/tw_observe.py").read_bytes()==src and
          digest(c.__file__)=="5b2eed9061b98ce6e3ec99573f5b3a278ca31cfe51d94e9323a5aa0e3821560c",
          "diagnostic observer binding")
    sampler=specialize(c._sampler,"source.endswith(ext)",
                        "(ext==base97 and source==rendered97 and pin==actual97)",
                        base97=base,rendered97=src,actual97=after)
    other=types.SimpleNamespace(**vars(c))
    other._sampler=sampler
    other.audit=private(c.audit,_audit=private(c._audit,_sampler=sampler))
    other.compare=specialize(c.compare,'a["source"] == b["source"]',
                              '(a["source"],b["source"]) == pair97',pair97=(before,after))
    depth=types.SimpleNamespace(audit=lambda root,arm,data:p.depth62._audit(other,root,arm,data))
    local=types.SimpleNamespace(cache41=other,depth62=depth,first_by_layer=p.first_by_layer)
    result=private(base_audit,p=local)(ctx,doc,a,left,owner)
    result.update(source_pair=[before,after],observer_equal=False,timing97=observe97.read(root),
                  diagnostic_exit=2,numerical_gate_passed=False,timing_authorized=False,formal=False)
    return result


def base_audit(ctx,doc,a,left,owner):
    import re
    check(owner==owner.resolve(strict=True) and owner.parent==ctx.scope and
          re.fullmatch(r"tw97-shadow\.[a-zA-Z0-9]{8}",owner.name) and
          (HOME/"start").read_bytes()==f.start(ctx,"Bobs",owner),"owner")
    inventory=HOME/"evidence"
    f.once(inventory,f.inventory(owner))
    f.check_list(owner,inventory,full=True)
    funcs=s.v.receipt_functions()
    b=private(f.observed,expected=s.expected,c=funcs)(ctx,owner,"Bobs")
    check([row["cached"] for row in b.arm["rows"]]==[0]+[16128]*33 and
          sum(step[1] for step in b.arm["steps"])==532480, "APC")
    path=owner/"Bobs"
    stats,_,_,_=funcs.receipts(path/"q38_weave","measure")
    weights=s.v.validate_weights(owner,stats)
    right=p.cache41.audit(path,b.arm)
    depth=p.depth62.audit(path,b.arm,right)
    raw=p.cache41.compare(left,right)
    pair=f.compare(a,b)
    focus=s.profile(a,b)
    first=p.first_by_layer(a,b,left,right)
    check(bool(first)==bool(raw["differences"]), "cache coverage")
    ok=(depth["ok"] is True and first is None and all(pair["gates"].values())
        and all(row["count"]==0 for row in focus.values()))
    return dict(plan=doc,owner=owner.name,cache=right["summary"],depth=depth,
                coverage=b.info["coverage"],resident=weights,inventory=digest(inventory),
                raw_comparison=raw,first_by_layer=first,comparison=pair,focus=focus,
                diagnostic_exit=0 if ok else 2,formal=False,numerical_gate_passed=False,
                timing_authorized=False,full_state_credit=False)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("helpers",type=Path)
    parser.add_argument("owner",type=Path,nargs="?")
    args=parser.parse_args()
    check((args.action=="audit")==bool(args.owner), "owner argument")
    ctx,doc,a,left=plan(args.helpers.resolve(strict=True))
    if args.action=="plan":
        print(encoded(doc).decode(),end="")
        return 0
    check((HOME/"plan.json").read_bytes()==encoded(doc),"changed plan")
    if args.action=="run":
        owner=ctx.h.owner_dir()
        check(owner.name.startswith("tw97-shadow."),"lease")
        with (HOME/"start").open("xb") as file:
            file.write(f.start(ctx,"Bobs",owner))
        private(f.base.run,expected=s.expected)(ctx,"Bobs")
        return 0
    result=audit(ctx,doc,a,left,args.owner)
    print(encoded(result).decode(),end="")
    return result["diagnostic_exit"]


if __name__=="__main__":
    sys.exit(main())

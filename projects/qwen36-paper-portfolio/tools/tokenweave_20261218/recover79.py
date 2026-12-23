"""S79 offline diagnostic only, never modify, admit or rerun a service.

The base S60 sampler needs its own suffix. Pin the new timing observer to its
exact derivation, require the original rejection, retain both source hashes.
"""
from pathlib import Path
import inspect
import sys
import types

import state79 as e
from state79 import digest,check,s,f,p,private,encoded,observe79

ORIG="47368c54d09751019c5d0403e67aefa00c29a81932640ad521369c44cda3708e"
ACTUAL="f90dac0e52a6b00536c7c3d672b47d44ac0a7504e150ca5ff7c299388427a194"
OWNER="tw79-fla.fXEk5QGu"
J="tw79-tail.xAj6GJFo"


def render(native,base):
    check(s.sha(native)==ORIG and native.endswith(base) and
          s.sha(base)==observe79.PARENT,"S60 source")
    new=native[:-len(base)]+observe79.render(base)
    check(s.sha(new)==ACTUAL,"S79 timing observer")
    return new


def specialize(fn,sub,value,**args):
    code=inspect.getsource(fn)
    check(code.count(sub)==1,"source anchor")
    ns=dict(fn.__globals__,**args)
    exec(compile(code.replace(sub,value),"<S79-read-only>","exec"),ns)
    return ns[fn.__name__]


def audit(d):
    home=d/J
    owner=d.parent/OWNER
    root=owner/"Bobs"
    check(e.HOME==home and digest(home/"launch.sha256")==
          "10903640b51f180198b97d1a272092f7dcf82f451857fe72f5aa09f9c14e73bd"
          and digest(home/"plan.json")=="c9d568f7b4d844d681bc525f1764af7a0a596cb27bd783dbf4f17490e3c59278"
          and (owner/"exit_code").read_bytes()==b"0\n","service termination")
    f.check_list(home,home/"launch.sha256",full=False)
    ctx,plan,a,left=e.plan(d/"pressure02")
    check(encoded(plan)==(home/"plan.json").read_bytes() and
          plan["before_sha"]==ORIG and plan["rendered_sha"]==ACTUAL,"launch derivation")
    c=p.cache41
    base=(s.ROOT/"cache41_probe.py").read_bytes()
    src=render((d.parent/p.NATIVE/"Aobs/site/tw_observe.py").read_bytes(),base)
    check((root/"site/tw_observe.py").read_bytes()==src and
          digest(c.__file__)=="5b2eed9061b98ce6e3ec99573f5b3a278ca31cfe51d94e9323a5aa0e3821560c"
          and digest(home/"evidence")==s.sha(f.inventory(owner)),"observer, reader or inventory")
    try:
        e.base_audit(ctx,plan,a,left,owner)
    except ValueError as exc:
        check("cache observer or auditor" in str(exc),"unexpected original rejection")
        rejected=str(exc)
    else:
        raise ValueError("S60 rejection missing")
    sampler=specialize(c._sampler,"source.endswith(ext)",
                        "(ext==base79 and source==rendered79 and pin==actual79)",
                        base79=base,rendered79=src,actual79=ACTUAL)
    other=types.SimpleNamespace(**vars(c))
    other._sampler=sampler
    other.audit=private(c.audit,_audit=private(c._audit,_sampler=sampler))
    other.compare=specialize(c.compare,'a["source"] == b["source"]',
                              '(a["source"],b["source"]) == pair79',pair79=(ORIG,ACTUAL))
    depth=types.SimpleNamespace(audit=lambda root,arm,data:p.depth62._audit(other,root,arm,data))
    local=types.SimpleNamespace(cache41=other,depth62=depth,first_by_layer=p.first_by_layer)
    result=private(e.base_audit,p=local)(ctx,plan,a,left,owner)
    result.update(source_pair=[ORIG,ACTUAL],original_rejection=rejected,
                  original_verdict_reproduced=True,observer_equal=False,
                  timing79=observe79.read(root),diagnostic_exit=2,
                  numerical_gate_passed=False,timing_authorized=False,formal=False)
    return result


if __name__=="__main__":
    print(encoded(audit(Path(sys.argv[1]).resolve(strict=True))).decode(),end="")

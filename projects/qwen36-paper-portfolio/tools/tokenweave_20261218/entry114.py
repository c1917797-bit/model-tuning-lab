"""Two independent native S38 ingress diagnostics. Never launch a performance arm."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import re
import observe38 as p
import ready114 as u
from ready114 import check, digest

HERE = Path(__file__).resolve().parent
ROLES = {"one":"tw114-n1","two":"tw114-n2"}


def plan(work):
    check(work.parent==HERE.parent and work.name=="tw38-oracle.PYEzbwtI","parent stack")
    for name,pin in (
            ("observe38.py","bf03e1fd8cb7f337f982c2c3b8432b508d1ff8b99520e5ed8318888e6428c351"),
            ("state38.py","27a42eda51a97c1485c0bea3d45f8104c5cae670e332d523c0919cf50a976540"),
            ("proof38.py","82a667c244ccdb4c5e8266ba707790cb3e5f2f6ccd1ce3ba98e9463f87ed1983")):
        check(digest(work/name)==pin,"source drift")
    check(Path(p.__file__).resolve()==work/"observe38.py" and
          Path(u.__file__).resolve()==HERE/"ready114.py","origin")
    ctx,_=p.setup(work)
    u.protocol(ctx.wire)
    entry,_=p.expected(ctx,Path("/plan/Aobs"),"Aobs",1)
    check(entry["free_admission"] and entry["plugin_hashes"]["tw_observe.py"]==u.S38
          and digest(ctx.cap.__file__)=="bb59ac2d69953b766ba598706f0b8595eddafbdcb4d76b8481e91e210b6ffd7b"
          and ctx.cap.WIDTH==32 and ctx.cap.OUTPUT==512 and ctx.cap.LENGTH==65536,"protocol")
    return ctx,dict(formal=False,performance_credit=False,diagnostic_only=True,
                    benchmark=False,env=ctx.env_sha,plugin=entry["plugin_hashes"],adapter=u.sources(),
                    reader=digest(__file__),service=entry["launcher_sha"])


def encoded(x):
    return (json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()


def anchor(ctx,role,owner):
    check(owner==owner.resolve(strict=True) and owner.parent==ctx.scope and
          re.fullmatch(ROLES[role]+r"\.[a-zA-Z0-9]{8}",owner.name),"MAIN stage")
    return encoded(dict(owner=owner.name,stage=role,package=digest(HERE/"launch.sha256")))


def reopen(ctx,role,owner):
    check((HERE/(role+".start")).read_bytes()==anchor(ctx,role,owner),"start")
    root=owner/"Aobs"
    plan=u.plan_for(root)
    expected,files=p.expected(ctx,root,"Aobs",plan["port"])
    check(plan==expected,"deployment")
    p.base.q64.check_site(root,files)
    side=u.reopen(root)
    obs=p.state38.obs
    _,_,pins=obs.trace(root/"q38_observe",65536,u.S38)
    summary=dict(owner=owner.name,plan_sha256=digest(root/"ENTRY_PLAN.json"),trace_sha256=pins,
                 first_trace_sha256=digest(root/"q38_first22/rank-0.jsonl"),
                 sse_set_sha256=sha256("".join(x["sse"] for x in side.rows.values()).encode()).hexdigest())
    arm=dict(summary=summary,layout=side.layout,events=side.events,rows=list(side.rows.values()),
             release=u.read(root/"client/CLIENT_RESULT.json")["release_ns"],pid=u.read(root/"pid.json")["pid"])
    side.state=p.state38.audit(root,arm)
    return side


def stats(side):
    index={v["worker"]:k for k,v in side.first.items() if v["worker"]>=0}
    check(set(index)==set(range(32)),"worker coverage")
    out=dict(state=side.state["summary"],receipt=digest(side.root/u.TRACE))
    for name in ("first_write_ns","last_write_ns"):
        order=sorted(side.trace,key=lambda x:x[name])
        out[name]=dict(same_position=sum(x["key"]==index[i] for i,x in enumerate(order)),
                       first_diff=next((i for i,x in enumerate(order) if x["key"]!=index[i]),None))
    return out


def main():
    action,base,*args=sys.argv[1:]
    ctx,doc=plan(Path(base).resolve(strict=True))
    if action=="plan" and not args:
        return doc
    check((HERE/"plan.json").read_bytes()==encoded(doc),"plan drift")
    if action=="run" and len(args)==1:
        role,=args
        owner=ctx.h.owner_dir()
        with (HERE/(role+".start")).open("xb") as f:
            f.write(anchor(ctx,role,owner))
        with u.diagnostic(ctx) as trial:
            p.private(p.base.run,expected=p.expected)(trial,"Aobs")
        return dict(complete=True,diagnostic_only=True)
    check(action=="audit" and len(args) in (1,2),"command")
    sides=[reopen(ctx,role,Path(arg)) for arg,role in zip(args,ROLES)]
    out=u.report(sides)
    out.update(details=[stats(x) for x in sides])
    if len(sides)==2:
        out["state"]=p.state38.compare(sides[0].state,sides[1].state)
        out["end_to_end_gate"]=False
    return out


if __name__=="__main__":
    sys.stdout.buffer.write(encoded(main()))

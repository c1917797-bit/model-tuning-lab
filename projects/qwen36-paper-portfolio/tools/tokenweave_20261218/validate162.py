"""Exercise the delivery wrapper with real configuration, never with a service."""
import json
from pathlib import Path
import sys
import run162 as r
from unittest.mock import patch


def dry(t,folder,out):
    plan=r.stage.bound(t,folder)
    out.mkdir(mode=0o700)
    # A deployment plan cannot qualify itself. Refuse before inspecting MAIN.
    fake=folder/str(t.k)/"plan.json"
    with patch.object(t.h,"owner_dir",side_effect=AssertionError("premature MAIN access")):
        try:
            r.run(t,folder,fake,r.digest(fake),plan["slots"][0]["key"])
        except (ValueError,RuntimeError,KeyError,AssertionError) as err:
            if "premature MAIN" in str(err):
                raise
            rejected=type(err).__name__
        else:
            raise ValueError("unqualified measurement")
    rows=[]
    for j,slot in enumerate(plan["slots"]):
        owner=out/slot["key"]
        owner.mkdir(mode=0o700)
        port=13000+j
        root,argv,env,count=r.stage.materialize(t,plan,slot,owner,port)
        expected,checked=r.entry(t,plan,slot,owner,port,None)
        r.check(expected["argv"]==argv and env==checked and count==(7 if j%2 else 0),
                "deployment")
        rows.append(dict(key=slot["key"],files=count,server=r.tag(r.profile(argv,t.k)),
                         additions=sorted(slot["plugin_env"])))
    r.check(len({v["server"] for v in rows})==1,"server difference")
    old=[]
    for arm in "AB":
        rec,raw=r.score.historical(t,arm)
        owner=t.d.parent/rec["owner"]
        root=owner/("native" if arm=="A" else "candidate")
        try:
            r.check_client(r.read(root/"client/CLIENT_RESULT.json"),plan["slots"]["AB".index(arm)],None)
        except (KeyError,ValueError):
            pass
        else:
            raise ValueError("historical record accepted")
        old.append(dict(owner=owner.name,client=rec["client_sha256"],wall_ns=rec["metrics"]["wall_ns"],
                        tree=r.tree(root),responses=len(raw),formal=False))
    return dict(plan=r.stage.BIND[t.k],profile=t.k,unqualified_rejection=rejected,
                arms=rows,historical=old,measured=False,formal_pairs=0)


if __name__=="__main__":
    d,k,folder,out=sys.argv[1:]
    ctx=r.score.context(Path(d).resolve(strict=True),int(k))
    print(json.dumps(dry(ctx,Path(folder),Path(out)),sort_keys=True,allow_nan=False))

"""Cross-check recurrent forks against earlier independent native outputs. No model inputs exported."""
from pathlib import Path
import json
import sys
import case27
import free26_sse as f
from q64_audit import closed,check,read,digest


def inspect(d,e,x):
    refs={role:d.parent/name for role,name in case27.CASES[32768][2].items()
          if role in ("A1","A2","preconnect","layout_observer")}
    refs.update(obs27=d.parent/"tw27-na32.twKm5Pps/Aobs",order28=d.parent/"tw28-match.5OrVm6Kt/Aobs")
    for n in (1,2):
        for a in "ab":
            item=read(x/f"q32-r{n}-{a}.json")
            path=e/item["owner"]/("native" if a=="a" else "candidate")
            check(digest(path/"client/CLIENT_RESULT.json")==item["receipt"],"client")
            refs[a+str(n)]=path
    plan=case27.core(read(refs["A1"]/"ENTRY_PLAN.json"))
    info={}
    for role,root in refs.items():
        closed(root.parent)
        item=read(root/"ENTRY_PLAN.json")
        if role[0] not in "ab":
            check(case27.core(item)==plan,"runtime "+role)
        info[role]=dict(owner=root.parent.name,manifest=digest(root.parent/"SHA256SUMS"),
                        entry=digest(root/"ENTRY_PLAN.json"))
    results={}
    for num in (15,22,28):
        key=f"request-{num:02d}"
        cases={z:f.read(root/"client"/key,32768) for z,root in refs.items()}
        check(all(p==cases["A1"][0] for p,_ in cases.values()),"same request")
        ids={z:seq for z,(_,seq) in cases.items()}
        results[key]=dict(first_vs_a1={z:f.first(ids["a1"],s) for z,s in ids.items()},
                          first_vs_b1={z:f.first(ids["b1"],s) for z,s in ids.items()},
                          first_vs_b2={z:f.first(ids["b2"],s) for z,s in ids.items()},
                          split_402={z:s[401]==ids["b1"][401] for z,s in ids.items()} if num==28 else {})
    return dict(owners=info,results=results,diagnostic_only=True)


if __name__=="__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])),sort_keys=True))

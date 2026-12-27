"""Compare two native schedules independently of their release and diagnostic references."""
import json
from pathlib import Path
import subprocess as sp
import sys
from q64_audit import check, read, digest
from cross213 import rows, diff
from loss208 import first_diff
from review209 import HOMES

CONTROLS={
    122:("tw215-native.mrwEzs3X","9c3abc0ee3a75b71e124c24b88efe1bb27fb5d482bbeca2076c5ed7bedfe58bf","native215.py",90),
    71:("tw216-native.yQs0VOVt","45d09f74380d2197f61bd3d9ea6d1902d1468bc80c8454eebe2463e92490ef5f","native216.py",384),
}


def shifted(left,right,start):
    a=[h for group in left for h in group]
    b=[h for group in right for h in group]
    check(a==b and a and all(left) and all(right),"input sequence")
    u=[pos for pos,g in enumerate(left) for _ in g]
    v=[pos for pos,g in enumerate(right) for _ in g]
    return [start+i for i,(x,y) in enumerate(zip(u,v,strict=True)) if x!=y]


def normalize(plan,root,role):
    e=dict(plan)
    args=list(e["argv"])
    p=args.index("--port")+1
    check(int(args[p])==e.pop("port") and e.pop("layout_source")==role and
          args[args.index("--num-gpu-blocks-override")+1]=="893","control configuration")
    args[p]="PORT"
    e["argv"]=args
    env=dict(e["plugin_env"])
    check(env.pop("PYTHONPATH")==str(root/"control") and env.pop("Q191_CONTROL")==str(root)
          and env.pop("Q191_INPUT_SHA")==digest(root/"input.json") and
          set(env)=={"VLLM_PLUGINS"} and env["VLLM_PLUGINS"].endswith(",q191_gate")
          and "q38_weave" not in env["VLLM_PLUGINS"] and e["wheel"] is None
          and e["arm"]=="C" and not e["formal"] and not e["profiling"],"non-native")
    e["plugin_env"]=env
    return e


def inspect(l,index):
    name,pin,script,count=CONTROLS[index]
    home=l/name
    check(digest(home/"launch.sha256")==pin and not (home/"failure.json").exists()
          and read(home/"terminal.json")==dict(formal=False,lossless=False),"controller")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=home,check=True)
    cwd=l.parent/"continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"/HOMES[32]
    results={}
    for role in "BD":
        path=home/f"audit{role}.json"
        before=digest(path)
        raw=sp.check_output([sys.executable,"-B",str(home/script),"audit",pin,role],cwd=cwd,timeout=300)
        check(raw==path.read_bytes() and before==digest(path),"audit changed")
        record=json.loads(raw)
        check(record["role"]==role and record["original"] and record["cache"]==632320
              and record["launch"]==pin and record["full_steps"] and record["exact"]==count
              and record["changed"]==record["reproduced"] and not record["differences"],"replay mismatch")
        root=l/record["owner"]/"diagnostic"
        params=normalize(read(root/"ENTRY_PLAN.json"),root,role)
        layout=read(root/"input.json")
        frames,table=rows(root)
        check(len(frames)+1==len(layout) and len(table)==count,"size")
        results[role]=(params,layout,frames,table,record,before)
    a,u,f,x,b,bp=results["B"]
    c,v,g,y,d,dp=results["D"]
    check(a==c and b["owner"]!=d["owner"] and u[-1]==v[-1],"setup")
    moved=[]
    packets=[]
    for left,right,m,n in zip(u[:-1],v[:-1],f,g,strict=True):
        check((m["first"],m["request"])==(n["first"],n["request"]),"packet")
        changes=shifted(left,right,m["first"])
        if changes:
            moved.extend(changes)
            packets.append(dict(start=m["first"],B=list(map(len,left)),D=list(map(len,right)),moved=changes))
    different=diff(x,y)
    check(set(b["changed"])^set(d["changed"])<=different<=set(b["changed"])|set(d["changed"]),"sets")
    pairs=sorted(different|({15468,15478} if index==122 else {9134}))
    return dict(index=index,receipts=[bp,dp],packets=packets,
                original_reproduced=[len(b["changed"]),len(d["changed"])],
                stable=count-len(different),different=sorted(different),
                changed_without_moving=sorted(different-set(moved)),
                detail=[dict(ordinal=j,first=first_diff(x[j][0],y[j][0]),
                             sizes=[len(x[j][0]),len(y[j][0])],ends=[x[j][1],y[j][1]]) for j in pairs],
                formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]),int(sys.argv[2])),sort_keys=True))

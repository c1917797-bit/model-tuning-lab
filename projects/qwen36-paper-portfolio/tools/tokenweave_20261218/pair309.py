"""Compare S307 Q32 122 to fully re-audited diagnostic native runs. No new serving."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys
from align192 import geometry


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def rows(p):
    data=json.loads((p/"RESPONSE.json").read_bytes())
    choices=sorted(data["choices"],key=lambda x:x["index"])
    need([x["index"] for x in choices]==list(range(len(choices))),"order")
    return [(x["token_ids"],x["text"],x["finish_reason"],x.get("stop_reason")) for x in choices]


def check(l,w):
    out={}
    base=None
    for name,folder,script,launch,arg,filename,role in (
        ("rc2","tw307-remaining.Kkn8k53Y","remaining307.py",
         "b4df7daf14293ac93c9a9d5eddcf17cae10088e272cc6c532cc5256a3cf6a4f5","122","result122.json","candidate"),
        *[(x,"tw262-native.sb9ZtsYY","native262.py",
           "0b68acb68d9335f933f4cc2293d3e97a895033892f448324c561b0ca0e47249a",x,"audit"+x+".json","diagnostic")
          for x in ("A","D")],
        *[(x,"tw263-place.zZBFow5v","control263.py",
           "1b069810f1461b9108f7ed465e89b59d5adefb602d22bb92031b1a1803866401",x,x+".json","native")
          for x in ("A1","A2")]):
        home=l/folder
        need(sha256((home/"launch.sha256").read_bytes()).hexdigest()==launch,"pin")
        sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=home,check=True)
        record=sp.check_output([sys.executable,"-B",str(home/script),"audit",launch,arg],cwd=w,timeout=420)
        need(record==(home/filename).read_bytes(),"readback")
        owner=json.loads(record)["owner"]
        root=l/owner/role
        frames=geometry(root)
        need([x["first"] for x in frames]==[15435,15467,15499],"packets")
        resp=[]
        inputs=[]
        for x in frames:
            path=root/("batch-%05d"%x["first"])
            inputs.append(json.loads((path/"REQUEST.json").read_bytes()))
            resp.append(rows(path))
        need(list(map(len,resp))==[32,32,26],"shape")
        if base is None:
            base=frames,resp,inputs
        need(inputs==base[2],"requests")
        matches=[sum(x==y for x,y in zip(a,b,strict=True)) for a,b in zip(base[1],resp,strict=True)]
        out[name]=dict(owner=owner,audit=sha256(record).hexdigest(),same=matches,
                       prefill=[[p[0] for p in x["prefill"]] for x in frames],
                       geometry=[x==y for x,y in zip(frames,base[0],strict=True)],
                       targets=[resp[1][n]==base[1][1][n] for n in (1,11)])
    return dict(compared_to="rc2",diagnostic_only=True,formal=False,lossless=False,services=out)


if __name__=="__main__":
    print(json.dumps(check(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))

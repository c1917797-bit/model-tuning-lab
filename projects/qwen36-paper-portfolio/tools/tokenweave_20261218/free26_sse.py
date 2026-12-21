"""Read-only, compare four independent SSE runs without exposing prompts or IDs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(path,width):
    req=json.loads((path/"request.json").read_bytes())
    check(req["min_tokens"]==req["max_tokens"]==512 and req["n"]==1 and req["stream"]
          and req["ignore_eos"] and req["return_token_ids"] and len(req["prompt"])==width,
          "request")
    rec=json.loads((path/"receipt.json").read_bytes())
    raw=(path/"response.sse").read_bytes()
    check(rec["key"]==path.name and rec["sse_sha256"]==sha256(raw).hexdigest(),"receipt")
    frames=[line[6:] for line in raw.splitlines() if line.startswith(b"data: ")]
    check(frames and frames[-1]==b"[DONE]" and frames.count(b"[DONE]")==1,"SSE finish")
    ids=[]
    closed=0
    for frame in frames[:-1]:
        event=json.loads(frame)
        for choice in event["choices"]:
            check(choice["index"]==0 and not closed,"choice")
            ids.extend(choice.get("token_ids") or [])
            if choice["finish_reason"] is not None:
                check(choice["finish_reason"]=="length","early EOS")
                closed+=1
    check(closed==1 and ids==rec["output_token_ids"] and len(ids)==512 and
          all(type(x) is int and x>=0 for x in ids),"HTTP ids")
    return req,ids


def first(x,y):
    check(len(x)==len(y)==512,"length")
    return next((i for i,(l,r) in enumerate(zip(x,y),1) if l!=r),None)


def compare(a,v,m,p):
    av=first(a,v)
    am=first(a,m)
    vm=first(v,m)
    same_split=bool(av and av==am and v[av-1]==m[am-1])
    ap=first(a,p)
    return dict(av=av,am=am,vm=vm,ap=ap,pm=first(p,m),pv=first(p,v),
                same_first_alternative=same_split,
                also_parent=bool(same_split and ap==av and p[ap-1]==v[av-1]))


def analyze(roots,width):
    rows={}
    for i in range(32):
        parts=[read(root/"client"/f"request-{i:02}",width) for root in roots]
        check(parts[0][0]==parts[1][0]==parts[2][0]==parts[3][0],"not identical requests")
        rows[f"{i:02}"]=compare(*(ids for _,ids in parts))
    return dict(width=width,owners=[x.parent.name for x in roots],
                exact={pair:sum(x[pair] is None for x in rows.values()) for pair in ("av","am","vm","ap","pm","pv")},
                all_same=sum(x["av"] is x["am"] is x["ap"] is None for x in rows.values()),
                shared_first=[k for k,x in rows.items() if x["same_first_alternative"]],
                shared_with_parent=[k for k,x in rows.items() if x["also_parent"]],
                details=rows,diagnostic_only=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("width",type=int,choices=[32768,65536])
    p.add_argument("roots",nargs=4,type=Path,metavar="A_or_V_or_M_or_P")
    opt=p.parse_args()
    check(len({x.resolve().parent for x in opt.roots})==4,"distinct owners")
    print(json.dumps(analyze(opt.roots,opt.width),sort_keys=True))

"""Independently verify dev5 isolated public-document probes before the 34-stream diagnostic."""
import json
import hashlib
from pathlib import Path
import sys


def require(test, message):
    if not test:
        raise ValueError(message)


def verify(root):
    def read(name):
        return json.loads((root / (name+".json")).read_bytes())
    require((root/"exit_code").read_text().strip()=="0" and read("cleanup")["server_exit"]==0, "cleanup")
    launch=read("launch")
    cmd=launch["command"]
    require(cmd[cmd.index("--max-num-batched-tokens")+1]=="8064" and
            cmd[cmd.index("--gpu-memory-utilization")+1]=="0.94" and
            json.loads(cmd[cmd.index("--speculative-config")+1])==
            {"method":"qwen3_5_mtp","num_speculative_tokens":1}, "geometry")
    public = ["fefd12b75a8ada89fcc75dff39b9470aa68df06cd613b334f7a92d02c3da9b56",
              "93ba1ffd678a3f620f843019138ae6b380d907ff5115f8fa020c1eee43bd5110"]
    require(launch["public"]==public, "fixture")
    ids = {}
    def tokens(name,n,m):
        record = read(name)
        choice = record["choices"][0]
        ids[name] = hashlib.sha256((record["id"]+"-0").encode()).hexdigest()
        require(choice["finish_reason"]=="length" and record["usage"]["prompt_tokens"]==n
                and record["usage"]["completion_tokens"]==m and len(choice["token_ids"])==m, "length "+name)
        return choice["token_ids"]
    tokens("warm",512,1)
    tokens("warm-full",16384,1)
    checks={}
    for name,n,m in [("auto",640,8),("shift",688,8),("negative",640,8),("long-hot",32768,512),("long-full",32768,512)]:
        a=tokens(("long-hot" if name=="long-full" else name)+"-off",n,m)
        b=tokens(name,n,m)
        require(a==b, name+" HTTP difference")
        checks[name]=dict(matched=len(a), output_sha256=hashlib.sha256(json.dumps(a).encode()).hexdigest(),
                          id22=a[21] if m>=22 else None)
    require(checks["long-hot"]["id22"]==11451, "native control drift")
    pids=set()
    shapes=set()
    for rank in range(4):
        who=read(f"workers/worker-{rank}")
        pids.add(who["serving_pid"])
        require(who["rank"]==rank and who["physical_npu"]==rank+2 and who["mtp"] and
                who["adapter"]=="0.30.0" and who["mode"]=="projection" and
                who["source_sha256"]=="9fa75d60e0dfb59c0edf230a440ed3ec54a44373e47f5aa94feb58dde625b54c", "binding")
        rows=[json.loads(line) for line in (root/f"workers/projection-{rank}.jsonl").read_text().splitlines()]
        require(all(all(r[k]==who[k] for k in ("rank","serving_pid","physical_npu","source_sha256"))
                    for r in rows), "detached evidence")
        warm=[r for r in rows if r["event"]=="warm"]
        hits=[r for r in rows if r["event"]=="hit"]
        require([r["segment_sha256"] for r in warm]==public and len(rows)==len(hits)+2 and
                all(r["admitted"] and r["finite"] for r in warm), "warm")
        require(set(r["request_id"] for r in hits)=={ids[k] for k in ("auto","shift","long-hot","long-full")},
                "negative control or unknown request")
        shape=[]
        for name,start,length in [("auto",80,512),("shift",112,512),("long-hot",3264,512),("long-full",3264,16384)]:
            cursor=start
            for r in hits:
                if r["request_id"] != ids[name]:
                    continue
                require(r["segment_sha256"]==public[int(length==16384)] and r["segment_start"]==start
                        and r["segment_length"]==length and r["logical_start"]==cursor
                        and r["projection_rows_reused"]==r["logical_end"]-cursor>0, "reuse coverage")
                require(r["verified"] and r["exact"] and "input_layernorm" in r["modules"]
                        and set(r["modules"])==set(r["reused_modules"])
                        and all(x["exact"] and x["differing_values"]==0 for x in r["modules"].values()), "numerical")
                shape.append((name,cursor,r["logical_end"],tuple(sorted(r["modules"]))))
                cursor=r["logical_end"]
            require(cursor==start+length, "incomplete "+name)
        shapes.add(tuple(shape))
    require(len(pids)==4 and len(shapes)==1,"TP4")
    return dict(run=root.name, checks=checks, routes=shapes.pop(), full_layer_skipped=0, formal=False)


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1]))))

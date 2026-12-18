"""SPC/0.30 isolated placement trial. Requires a local HYPIC auto validation directory."""
from argparse import ArgumentParser
from collections import OrderedDict
import json
from pathlib import Path
import re
from zipfile import ZipFile

from hypic_multi_probe import body, encode, parse, prefix_sha, require, save, send, sha
from audit_hypic_multi_probe import check_launch, check_worker, lines, read
from placement_linear import solve


def build(base, model):
    # Derive the new traffic from the intact chat tails. No raw samples enter Git.
    source = base/"active.json"
    require(sha(source.read_bytes())=="91bdafb06654dbb8e38a55f843804d32450d655cbfdf762efc9470d748121183",
            "changed source")
    data = read(source)
    anchor = data["warm"]
    rows = []
    for row in data["rows"]:
        n = row["chat_tokens"]
        prompt = anchor[:24576-n] + row["prompt"][-n:]
        depth = next((i for i,(x,y) in enumerate(zip(anchor,prompt)) if x!=y), len(prompt))
        rows.append((row["index"],prompt,row["reference"],depth))
    train = [r[3] for r in rows[::2]]
    test = rows[1::2]
    fixed = (8192,12288)
    dp = solve(train)
    require(len(dp)==2 and sum(dp)<=sum(fixed), "incomparable checkpoint budget")
    cases, requests = [], []

    def add(group, name, ids, ref, mode, size):
        cap = 32 if ref else 1
        raw = body(model,ids,cap)
        cases.append(dict(index=len(cases),group=group,wave=name,name=name,reference=ref,
                          prompt_tokens=len(ids),max_tokens=cap,expected_mode=mode,prefix_tokens=size,
                          prefix_sha=prefix_sha(ids[:size]),request_sha256=sha(raw)))
        requests.append(raw)

    for name,plan in (("fixed",fixed),("dp",dp)):
        if name=="dp":
            # Ordinary disjoint requests evict both generations. Keep the same
            # interlude in A. The audit verifies the actual replacement order.
            for i in range(2):
                add("evict",f"reset{i}",[7000+i]*1152,None,"cold",1024)
        # Descending order is necessary, otherwise the earlier shallow hit
        # consumes the deeper warmup without constructing the second state.
        for n in reversed(plan):
            add("build",f"{name}_{n}",anchor[:n+128],None,"cold",n)
        for index,prompt,answer,depth in test:
            checkpoint = max((x for x in plan if x<=depth),default=0)
            require(checkpoint>0,"this two-entry fixture requires positive coverage")
            add(name,str(index),prompt,answer,"hot",checkpoint)
        for i in range(3):
            index,prompt,answer,depth = test[0]
            add(name+"_repeat",str(i),prompt,answer,"hot",max(x for x in plan if x<=depth))
    plans = {"fixed":fixed,"dp":dp}
    return dict(model=model,fixture_sha256=sha(source.read_bytes()), cases=cases, plans=plans,
                train=train,test=[x[3] for x in test],
                client_sha256=sha(Path(__file__).read_bytes()),planner_sha256=sha((base/"placement_linear.py").read_bytes()),
                manifest_sha256=sha((base/"manifest.json").read_bytes()),
                coverage={k:sum(max(v for v in plan if v<=d) for d in [r[3] for r in test]) for k,plan in plans.items()}),requests


def run(args,config,requests):
    m = re.fullmatch(r"http://127\.0\.0\.1:(\d+)",args.url)
    require(m is not None, "loopback only")
    folder = args.output
    folder.mkdir(mode=0o700)
    save(folder/"config.json",config)
    with (folder/"details.jsonl").open("xb") as file:
        for case,raw in zip(config["cases"],requests,strict=True):
            result = send(int(m[1]),folder,case,raw)
            file.write(encode(result)+b"\n")
            file.flush()
    save(folder/"summary.json",dict(n=len(requests),coverage=config["coverage"]))


def replay(stage, config, requests):
    folder = stage/"probe"
    require(encode(read(folder/"config.json"))==encode(config),"changed config")
    rows = lines(folder/"details.jsonl")
    require(len(rows)==len(requests)==len({r["response_id"] for r in rows}), "incomplete run")
    for case,raw,row in zip(config["cases"],requests,rows,strict=True):
        stem = f'{case["index"]:03d}'
        require((folder/(stem+".request")).read_bytes()==raw, "request mismatch")
        parsed = parse(case,(folder/(stem+".body")).read_bytes())
        require(row["status"]==200 and all(row[k]==v for k,v in parsed.items()),"HTTP mismatch")
    return rows


def audit(a,b,wheel,cfg,requests):
    check_launch(a,b,sha(wheel.read_bytes()))
    left,right = [replay(stage,cfg,requests) for stage in (a,b)]
    events = lines(b/"prefix/scheduler.jsonl")
    require(len(events)==len(right), "scheduler coverage")
    cold,hot,entries = [],OrderedDict(),{}
    for r,e in zip(right,events,strict=True):
        rid = e["request_id"]
        require(re.fullmatch(re.escape(r["response_id"])+r"-0(?:-[a-fA-F0-9]{8})?",rid), "unbound response")
        require((e["mode"],e["prefix_sha"],e["prefix_tokens"])==
                (r["expected_mode"],r["prefix_sha"],r["prefix_tokens"]),"checkpoint mismatch")
        key = (e["slot"],e["epoch"],e["prefix_sha"],e["prefix_tokens"])
        ticket = sha(rid.encode())
        if e["mode"]=="cold":
            require(e["num_computed_tokens"]==0 and e["num_scheduled_tokens"]==key[-1],"cold width")
            entries[key[0]]=key
            cold.append((key,ticket))
        else:
            require(entries.get(key[0])==key and e["num_computed_tokens"]==key[-1],"stale hit")
            hot[(e["step"],key)]=[ticket]
    with ZipFile(wheel) as z:
        code = sha(z.read("hypic_prefix/boundary.py"))
    ranks=[check_worker(lines(b/f"prefix/worker-{i}.jsonl"),i,code,cold,hot) for i in range(4)]
    require({x["physical"] for x in ranks}=={2,3,4,5},"device map")
    results={}
    for group in ("fixed","dp","fixed_repeat","dp_repeat"):
        pairs = [(r,s) for r,s in zip(left,right) if r["group"]==group]
        results[group]=dict(n=len(pairs),A=sum(r["correct"] for r,s in pairs),
                            B=sum(s["correct"] for r,s in pairs),
                            exact=sum(r["ids"]==s["ids"] and r["finish"]==s["finish"] for r,s in pairs),
                            reused=sum(s["prefix_tokens"] for r,s in pairs))
    return dict(plans=cfg["plans"],test=cfg["test"],train=cfg["train"],coverage=cfg["coverage"],
                results=results,ranks=ranks)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("action",choices=("run","plan","audit"))
    for name in ("data","ensemble","manifest","tokenizer","output","a","b","wheel"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--url")
    p.add_argument("--model",default="qwen38-27b")
    args=p.parse_args()
    cfg,req=build(Path(__file__).resolve().parent,args.model)
    if args.action=="run":
        run(args,cfg,req)
    elif args.action=="audit":
        print(json.dumps(audit(args.a,args.b,args.wheel,cfg,req)))
    else:
        print(json.dumps({k:v for k,v in cfg.items() if k!="cases"}))

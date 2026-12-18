"""Audit paired HYPIC HTTP, scheduler and four-rank evidence for the multi-prefix probe."""
import argparse
from collections import Counter, OrderedDict
import json
from pathlib import Path
import re
from zipfile import ZipFile

from hypic_multi_probe import DOCS, MIXED, SERIAL, require, score, sha


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def check_launch(a, b, wheel_digest):
    common = []
    for path, arm in ((a,"A"),(b,"B")):
        launch = read(path/"launch.json")
        pid = read(path/"pid.json")
        done = read(path/"cleanup.json")
        require((path/"exit_code").read_text().strip()=="0" and done["server_exit"]==0 and
                pid["pid"]==done["pid"]>0 and int(pid["start_ticks"])>0, "unclean "+arm)
        require(launch.pop("arm")==arm and launch.pop("wheel")==(wheel_digest if arm=="B" else None),
                "service identity")
        cmd = launch["cmd"]
        plugins = launch["plugin_list"].split(",")
        if arm=="B":
            require(cmd.pop()=="--enable-hypic" and plugins.pop()=="hypic_prefix", "missing opt-in")
        else:
            require(not (path/"prefix").exists(), "unexpected control trace")
        require("--enable-hypic" not in cmd and plugins==
                ["ascend","ascend_kv_connector","ascend_model_loader","ascend_service_profiling","ascend_model"],
                "unexpected plugin")
        launch["plugin_list"] = plugins
        require(cmd.count("--port")==1, "service port")
        port = cmd.index("--port")+1
        require(0<int(cmd[port])<=65535, "invalid port")
        cmd[port] = "PORT"
        for k,v in (("--host","127.0.0.1"),("--dtype","bfloat16"),("--tensor-parallel-size","4"),
                    ("--mamba-cache-mode","none"),("--mamba-ssm-cache-dtype","float32")):
            require(cmd.count(k)==1 and cmd[cmd.index(k)+1]==v, "different "+k)
        require({"--no-enable-prefix-caching","--enable-chunked-prefill","--async-scheduling"}<=set(cmd)
                and not {"--speculative-config","--enable-prefix-caching","--enforce-eager"}.intersection(cmd),
                "incompatible flags")
        cfg = read(path/"probe"/"config.json")
        require(launch["client"]==cfg["client_sha256"] and launch["manifest"]==cfg["manifest_sha256"]
                and cmd[cmd.index("--served-model-name")+1]==cfg["model"], "probe identity")
        common.append(launch)
    require(common[0]==common[1], "confounded services")
    return common[0]


def check_case(row):
    i = row["index"]
    if i==0:
        expected = ("warmup","cold",16384,32768)
    elif i<23:
        expected = ("choice","hot",16384,32768)
    elif i==23:
        require(row["prompt_tokens"]<1024, "short input expected")
        expected = ("short","native",0,row["prompt_tokens"])
    else:
        key,extra,mode = (SERIAL+MIXED)[i-24]
        n = DOCS[key][0]
        require(row["name"]==key+str(i-24), "retrieval label")
        expected = ("retrieval",mode,n,n+extra)
    require((row["group"],row["expected_mode"],row["prefix_tokens"],row["prompt_tokens"])==expected,
            "changed case "+str(i))


def replay(details, records):
    """Match by response identity, in scheduler order, not HTTP completion order."""
    require(len(details)==len(records)==36 and {r["index"] for r in details}==set(range(36)),
            "incomplete probe")
    by_http = {r["response_id"]:r for r in details}
    require(len(by_http)==36, "duplicate response")
    lru, cold, hot, evictions = OrderedDict(), [], OrderedDict(), []
    counters, hits, hashes = Counter(), Counter(), set()
    routes, last_step, last_wave, epoch, skipped = [], -1, -1, 0, 0
    for entry in records:
        rid = entry["request_id"]
        match = re.fullmatch(r"(.+)-0-[a-fA-F0-9]{8}",rid)
        require(match and match[1] in by_http, "unknown or duplicate scheduler request")
        row = by_http.pop(match[1])
        check_case(row)
        idx = row["index"]
        wave = 1 if 1<=idx<=22 else min(idx,32)
        step = entry["step"]
        require(step>=last_step and wave>=last_wave and (wave==last_wave or step>last_step),
                "inconsistent wave order")
        last_step,last_wave = step,wave
        mode, digest, width = entry["mode"],entry["prefix_sha"],entry["prefix_tokens"]
        s, e = entry["slot"],entry["epoch"]
        require((mode,digest,width)==(row["expected_mode"],row["prefix_sha"],row["prefix_tokens"]),
                f"wrong route for request {idx}: {mode}")
        count = entry["num_scheduled_tokens"]
        require(0<count<=row["prompt_tokens"] and entry["num_computed_tokens"]==(width if mode=="hot" else 0),
                "invalid allocation")
        counters[mode] += 1
        if mode=="native":
            require(s is e is digest is None and width==0, "fallback accepted an external prefix")
            continue
        require(type(s) is int and s in (0,1) and type(e) is int and e>0 and
                re.fullmatch("[0-9a-f]{64}",digest), "invalid slot identity")
        key = (s,e,digest,width)
        hashes.add(digest)
        ticket = sha(rid.encode())
        if mode=="cold":
            require(count==width and e>epoch and all(x[2]!=digest for x in lru.values()),
                    "stale or redundant publication")
            epoch = e
            if len(lru)==2:
                victim, old = lru.popitem(last=False)
                require(victim==s, "wrong LRU victim")
                evictions.append(dict(index=idx,slot=s,old_epoch=old[1],new_epoch=e))
            require(s not in lru, "premature eviction")
            lru[s] = key
            cold.append((key,ticket))
        else:
            require(lru.get(s)==key and 2<=count<=row["prompt_tokens"]-width, "stale cache hit")
            lru.move_to_end(s)
            hits[row["group"]] += 1
            skipped += width
            hot.setdefault((step,key),[]).append(ticket)
        if row["group"]=="retrieval":
            routes.append(dict(name=row["name"],step=step,mode=mode,slot=s,epoch=e,tokens=width))
    require(not by_http and counters==dict(cold=5,hot=30,native=1) and len(hashes)==4 and
            len(evictions)==3 and hits==dict(choice=22,retrieval=8), "missing route coverage")
    summary = dict(counts=dict(counters),hits_by_group=dict(hits),distinct_prefixes=len(hashes),
                   reused_input_tokens=skipped,evictions=evictions,retrieval=routes)
    return summary, cold, hot, lru


def event_key(row):
    return row["slot"],row["epoch"],row["prefix"],row["tokens"]


def check_worker(log, rank, code, cold, hot):
    first, *events = log
    require(all(x["rank"]==rank for x in log) and first["event"]=="init" and first["code"]==code
            and first["world_size"]==4 and first["graph"]=="FULL_DECODE_ONLY"
            and first["logical"]>=0 and first["pid"]>0, "worker initialization")
    current, sizes, inspected = {}, {}, set()
    expected = iter(hot.items())
    pending, count, published = None,0,0
    for row in events:
        kind, key = row["event"], event_key(row)
        slot,epoch,_,tokens = key
        if kind=="publish":
            require(pending is None and published<len(cold) and cold[published]==(key,row["request"])
                    and 0<row["nbytes"]<=512*1024**2, "wrong publication")
            current[slot] = key
            sizes[epoch] = row["nbytes"]
            published += 1
            continue
        require(current.get(slot)==key, "restore before publication or after eviction")
        if kind=="readback":
            require(pending is None and row["checked"]==128 and key not in inspected, "bad readback")
            pending = (key,row["request"])
            continue
        require(kind=="restore" and row["kv_writer"]=="reshape_and_cache" and
                (row["kv"],row["recurrent"],row["conv"])==(16,48,48), "wrong restore path")
        item = next(expected,None)
        require(item and item[0][1]==key and item[1]==row["requests"], "wrong restore group")
        if key not in inspected:
            require(pending==(key,row["requests"][0]), "missing first readback")
            inspected.add(key)
            pending = None
        else:
            require(pending is None, "misplaced readback")
        count += len(row["requests"])
    require(pending is None and published==len(cold) and next(expected,None) is None,
            "incomplete worker records")
    return dict(rank=rank,physical=first["physical"],logical=first["logical"],pid=first["pid"],
                publications=published,hits=count,readback_epochs=sorted(k[1] for k in inspected),
                bytes_per_epoch=sizes)


def verify(a,b,wheel):
    digest = sha(wheel.read_bytes())
    common = check_launch(a,b,digest)
    report = score(a/"probe",b/"probe")
    base = b/"prefix"
    summary,cold,hot,lru = replay(lines(b/"probe"/"details.jsonl"),lines(base/"scheduler.jsonl"))
    with ZipFile(wheel) as archive:
        code = sha(archive.read("hypic_prefix/boundary.py"))
    ranks = []
    for rank in range(4):
        require(not any((base/"tickets"/str(rank)).iterdir()), "unconsumed ticket")
        for slot,key in lru.items():
            ready = base/f"slot-{slot}-rank-{rank}.ready"
            require(not ready.is_symlink() and ready.read_text().strip()==str(key[1]), "stale ready marker")
        log = lines(base/f"worker-{rank}.jsonl")
        ranks.append(check_worker(log,rank,code,cold,hot))
    require({x["physical"] for x in ranks}=={2,3,4,5} and len({x["pid"] for x in ranks})==4
            and all(x["bytes_per_epoch"]==ranks[0]["bytes_per_epoch"] for x in ranks), "rank evidence")
    report["worker_hits"] = summary["counts"]["hot"]
    return dict(score=report, routing=summary, ranks=ranks, wheel=digest,
                common=common, verified_receipts=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("a","b","wheel"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.a,args.b,args.wheel),allow_nan=False))

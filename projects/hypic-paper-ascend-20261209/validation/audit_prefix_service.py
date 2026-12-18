"""Check both services, all scheduled public prefix requests and all four ranks."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
from zipfile import ZipFile

from audit_prefix_waves import audit


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(r) for r in path.read_bytes().splitlines()]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def service(path, arm):
    plan = read(path/"launch.json")
    pid, cleanup = read(path/"pid.json"), read(path/"cleanup.json")
    require((path/"exit_code").read_text().strip() == "0" and
            pid["pid"] == cleanup["pid"] and int(pid["start_ticks"]) > 0
            and cleanup["server_exit"] == 0 and plan["arm"] == arm, "incomplete "+arm)
    cmd = list(plan["cmd"])
    cmd[cmd.index("--port")+1] = "PORT"
    fixed = {"--host":"127.0.0.1", "--max-model-len":"40960", "--max-num-seqs":"32",
             "--tensor-parallel-size":"4", "--mamba-cache-mode":"none", "--dtype":"bfloat16"}
    require(all(cmd.count(k) == 1 and cmd[cmd.index(k)+1] == v for k,v in fixed.items()), "geometry")
    require(all(x in cmd for x in ("--async-scheduling","--no-enable-prefix-caching",
            "--enable-chunked-prefill")) and not set(cmd).intersection({"--enable-prefix-caching",
            "--speculative-config", "--enforce-eager","--no-async-scheduling"}), "service flags")
    graph = json.loads(cmd[cmd.index("--compilation-config")+1])
    require(graph["cudagraph_mode"] == "FULL_DECODE_ONLY" and graph["mode"] == 3, "decode graphs")
    plugins = plan["plugin_list"].split(",")
    if arm == "B":
        require(plugins.pop() == "hypic_prefix", "missing independent plugin")
    require(plugins == ["ascend","ascend_kv_connector","ascend_model_loader",
                        "ascend_service_profiling","ascend_model"], "unexpected extension")
    log = (path/"server.stdout").read_text(errors="replace")
    require("Graph capturing finished" in log and "'async_scheduling': True" in log
            and "'enable_prefix_caching': False" in log, "activation logs")
    common = {k:v for k,v in plan.items() if k not in ("wheel","arm","plugin_list","cmd")}
    return dict(common, cmd=cmd), plan["wheel"]


def verify_workers(folder, wheel):
    key = "c4bc0572a51a9e898a84cd6ffbc0c933d2b1eedc34caee98f6149d49b63b8b4f"
    with ZipFile(wheel) as z:
        code = sha(z.read("hypic_prefix/boundary.py"))
    root = folder/"prefix"
    scheduler = lines(root/"scheduler.jsonl")
    mapping = {}
    responses = []
    for rd in range(1,4):
        for row in read(folder/"waves"/f"round-{rd:02}"/"summary.json")["requests"]:
            base = row["response_id"]
            found = [r for r in scheduler if re.fullmatch(re.escape(base)+r"-0(?:-[a-fA-F0-9]{8})?",r["request_id"])]
            require(len(found) == 1, "response outside scheduler "+base)
            r, = found
            token = sha(r["request_id"].encode())
            require(token not in mapping, "reused scheduler ID")
            mapping[token] = (rd,row["index"])
            require(r["mode"] in ("cold","hot") and r["prefix_sha"] == key, "missing prefix")
            require(r["num_computed_tokens"] == (16384 if r["mode"]=="hot" else 0), "offset")
            if row["index"] >= 2:
                responses.append(token)
    require(len(mapping) == len(scheduler) == 126 and len(responses) == 120, "service inventory")
    hot = {sha(r["request_id"].encode()) for r in scheduler if r["mode"]=="hot"}
    require({t.name for t in (root/"tickets").iterdir()} == hot and
            all((root/"tickets"/t).read_text().strip() == key for t in hot), "unbound tickets")
    ranks = []
    for rank in range(4):
        records = lines(root/f"worker-{rank}.jsonl")
        require(all(r["rank"] == rank for r in records), "rank identity")
        init, = [r for r in records if r["event"] == "init"]
        pub, = [r for r in records if r["event"] == "publish"]
        verify, = [r for r in records if r["event"] == "readback"]
        require(init["physical"] == rank+2 and init["code"] == code and init["graph"] == "FULL_DECODE_ONLY"
                and pub["prefix"]==key and pub["request"] in mapping and pub["request"] not in hot
                and verify["request"] in hot and verify["checked"] == 128
                and (root/f"rank-{rank}.ready").read_text().strip()==key, "worker publication or readback")
        restored = []
        for record in records:
            if record["event"] == "restore":
                require(record["tokens"]==16384 and record["prefix"]==key and
                        (record["kv"],record["recurrent"],record["conv"]) == (16,48,48), "repair coverage")
                restored.extend(record["requests"])
        require(Counter(restored) == Counter(list(hot)), "worker/scheduler disagreement")
        ranks.append(dict(rank=rank, nbytes=pub["nbytes"], hits=len(restored), first_readback=128))
    by_round = [sum(t in hot and mapping[t][0]==r for t in responses) for r in (1,2,3)]
    return dict(ranks=ranks, measured_hits=by_round, measured_skipped_tokens=sum(by_round)*16384,
                complete=by_round == [40]*3)


def paired(a,b,manifest,wheel):
    args,empty = service(a,"A")
    second,expected = service(b,"B")
    require(args==second and empty is None and not (a/"prefix").exists() and
            expected == sha(wheel.read_bytes()), "unmatched environment or code")
    if read(a/"waves"/"config.json")["sampling"].get("ignore_eos") is True:
        from audit_fixed_prefix_waves import audit as inspect_responses
    else:
        inspect_responses = audit
    report = inspect_responses(a/"waves",b/"waves",manifest)
    require(report["manifest_sha256"] == args["manifest"] and report["client_sha256"] == args["client"],
            "benchmark identity")
    hits = verify_workers(b,wheel)
    metrics = {}
    for key in ("output_tokens_per_s","ttft_s","tpot_s","e2e_s","wall_s"):
        x,y = (mean(pair[k][key] for pair in report["pairs"]) for k in ("A","B"))
        metrics[key] = dict(A=x,B=y,pct=(y/x-1)*100)
    full = all(pair[k]["output_tokens"]==40960 and pair[k]["short"]==0 and
               all(n==40 for n in pair[k]["latency_samples"].values()) for pair in report["pairs"] for k in ("A","B"))
    return dict(metrics=metrics, prefix=hits, measured=report["measured_totals"], all_full_length=full,
                complete_throughput_check=bool(hits["complete"] and full),
                client=report, common=args, wheel=expected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("A","B","manifest","wheel"):
        p.add_argument(name, type=Path)
    opt = p.parse_args()
    print(json.dumps(paired(opt.A,opt.B,opt.manifest,opt.wheel),allow_nan=False))

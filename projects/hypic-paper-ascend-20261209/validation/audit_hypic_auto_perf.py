"""Recompute 3 x 40 paired fixed-output metrics. Verify client, installation and TP coverage."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
from statistics import mean
from zipfile import ZipFile

from audit_prefix_service import service, read, sha, lines, require
from audit_fixed_prefix_waves import audit


def verify(a,b,manifest,wheel):
    args, left = service(a,"A")
    second, right = service(b,"B")
    require(second["cmd"].pop()=="--enable-hypic" and "--enable-hypic" not in args["cmd"], "flag")
    # These are different service drivers, with actual argv, client, input,
    # base environment and explicit differences verified independently.
    launchers = (args.pop("launcher"), second.pop("launcher"))
    require(args==second and left is None and not (a/"prefix").exists() and
            right==sha(wheel.read_bytes()), "unmatched environment or code")
    report = audit(a/"waves",b/"waves",manifest)
    require(report["manifest_sha256"]==args["manifest"] and report["client_sha256"]==args["client"],
            "benchmark identity")
    full = all(pair[k]["output_tokens"]==40960 and pair[k]["short"]==0 and
               all(n==40 for n in pair[k]["latency_samples"].values()) for pair in report["pairs"] for k in ("A","B"))
    require(full and len(report["pairs"])==3, "need 3 x 40 x 1024 per arm")
    key = "c4bc0572a51a9e898a84cd6ffbc0c933d2b1eedc34caee98f6149d49b63b8b4f"
    root = b/"prefix"
    sched = lines(root/"scheduler.jsonl")
    used,hot = set(),set()
    cold, = [r for r in sched if r["mode"]=="cold"]
    require(len(sched)==126 and cold["prefix_sha"]==key and cold["num_computed_tokens"]==0
            and cold["num_scheduled_tokens"]==16384 and cold["epoch"]==1, "cold publication")
    counts = [0]*3
    for i in range(3):
        data = read(b/"waves"/f"round-{i+1:02}"/"summary.json")
        for req in data["requests"]:
            row, = [r for r in sched if re.fullmatch(re.escape(req["response_id"])+r"-0(?:-[a-fA-F0-9]{8})?",r["request_id"])]
            tok = sha(row["request_id"].encode())
            require(tok not in used, "duplicate request")
            used.add(tok)
            if row["mode"]=="hot":
                require(row["num_computed_tokens"]==row["prefix_tokens"]==16384
                        and row["slot"]==cold["slot"] and row["epoch"]==cold["epoch"]
                        and row["prefix_sha"]==key, "admitted state")
                hot.add(tok)
                counts[i]+=int(req["index"]>=2)
    require(counts==[40]*3 and len(used)==126,"missing hit")
    with ZipFile(wheel) as archive:
        code = sha(archive.read("hypic_prefix/boundary.py"))
    for rank in range(4):
        rows = lines(root/f"worker-{rank}.jsonl")
        init, = [r for r in rows if r["event"]=="init"]
        saved, = [r for r in rows if r["event"]=="publish"]
        check, = [r for r in rows if r["event"]=="readback"]
        require(init["physical"]==rank+2 and init["code"]==code and init["graph"]=="FULL_DECODE_ONLY"
                and saved["request"]==sha(cold["request_id"].encode()) and saved["prefix"]==key
                and check["request"] in hot and check["checked"]==128, "rank initialization")
        restored = []
        for r in rows:
            require(r["rank"]==rank,"rank mismatch")
            if r["event"]=="restore":
                require((r["kv"],r["recurrent"],r["conv"])==(16,48,48) and r["tokens"]==16384
                        and r["prefix"]==key and r["epoch"]==1 and r["slot"]==cold["slot"], "state")
                restored.extend(r["requests"])
        require(Counter(restored)==Counter(list(hot)) and not any((root/"tickets"/str(rank)).iterdir()),
                "incomplete restores")
    metrics = {}
    rounds = []
    for pair in report["pairs"]:
        rounds.append({k:{metric:pair[k][metric] for metric in
            ("output_tokens","output_tokens_per_s","ttft_s","tpot_s","e2e_s","wall_s")} for k in ("A","B")})
    for key in ("output_tokens_per_s","ttft_s","tpot_s","e2e_s","wall_s"):
        x,y = (mean(pair[k][key] for pair in rounds) for k in ("A","B"))
        metrics[key] = dict(A=x,B=y,pct=(y/x-1)*100)
    return dict(metrics=metrics, rounds=rounds, prefix_hits=counts, readback_per_rank=128, wheel=right,
                measured=report["measured_totals"], all_full_length=full, launchers=launchers,
                client=report["client_sha256"], manifest=report["manifest_sha256"])


if __name__=="__main__":
    print(json.dumps(verify(*map(Path,sys.argv[1:])),allow_nan=False))

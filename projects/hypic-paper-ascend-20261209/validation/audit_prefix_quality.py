"""Audit the natural LongBench phases separately from a forced-hit intervention."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from audit_prefix_service import lines, read, require, service, sha
from prefix_quality import ais, encode, prepare, read_run, score

KEY = "c4bc0572a51a9e898a84cd6ffbc0c933d2b1eedc34caee98f6149d49b63b8b4f"


def initial_events(path, code, phase):
    # The recorded prefix at the end of the ordinary phase must still be a
    # byte-for-byte prefix of the append-only files after the intervention.
    original = read(path/(phase+"-events.json"))
    require(phase in ("natural", "pre-challenge"), "unknown phase")
    workers = {f"worker-{i}.jsonl" for i in range(4)}
    # The scheduler can be initialized lazily on the first request.
    require(original.keys()==workers | {"scheduler.jsonl"} or
            (phase=="pre-challenge" and original.keys()==workers), "logs missing")
    native = 0
    for name, state in original.items():
        history = (path/"prefix"/name).read_bytes().splitlines(keepends=True)
        require(0<=state["lines"]<=len(history), "line count")
        chunk = b"".join(history[:state["lines"]])
        require(sha(chunk)==state["sha256"], "log prefix mismatch")
        if name=="scheduler.jsonl":
            if phase=="natural":
                expected = [r["response_id"] for f in (path/"quality").glob("*/details.jsonl")
                            for r in lines(f)]
                native = check_native([json.loads(x) for x in chunk.splitlines()], expected)
            else:
                require(chunk==b"", "unexpected scheduler activity")
        else:
            row, = [json.loads(x) for x in chunk.splitlines()]
            require(row["event"]=="init" and row["code"]==code and row["physical"]==row["rank"]+2
                    and name==f'worker-{row["rank"]}.jsonl', "natural worker events")
    return dict(phase=phase, native=native, admissions=0, restores=0)


def check_native(records, expected):
    require(len(expected)==len(set(expected))==len(records)==383, "expected smoke plus three full rounds")
    ids = set(expected)
    for row in records:
        require(row["mode"]=="native" and row["prefix_sha"] is None and
                row["num_computed_tokens"]==0 and row["num_scheduled_tokens"]>0,
                "unexpected prefix state in unmodified QA")
        rid = row["request_id"]
        key = rid if rid in ids else re.sub(r"-[a-fA-F0-9]{8}$","",rid)
        require(key in ids, "unknown or duplicate native request")
        ids.remove(key)
    require(not ids, "missing native request")
    return len(records)


def inspect_responses(path, fixture, count=8):
    folder = path/"challenge"
    require(read(path/"challenge-exit.json")=={"code":0}, "missing stress trial")
    rows = read(folder/"results.json")
    require(len(rows)==len(fixture["rows"])==count, "trial count")
    for item, row in zip(fixture["rows"], rows):
        idx = item["index"]
        require(row["index"]==idx and len(item["prompt"])==32768
                and item["prompt"][:16384]==fixture["warm"][:16384], "prompt")
        body = encode(dict(model="qwen38-27b",prompt=item["prompt"],max_tokens=1024,seed=0,
                           temperature=0,stream=False,ignore_eos=False,return_token_ids=True))
        raw = read(folder/f"{idx}.body")
        choice, = raw["choices"]
        pred, correct = ais.score_case("longbenchv2",choice["text"],item["reference"])
        require(sha(body)==row["request_sha256"] and row["response_id"]==raw["id"]
                and row["prediction"]==pred and row["correct"]==correct
                and row["ids"]==choice.get("token_ids") and row["finish"]==choice["finish_reason"]
                and sha(choice["text"].encode())==row["text_sha256"]
                and row["completion_tokens"]==raw["usage"]["completion_tokens"]
                and raw["usage"]["prompt_tokens"]==32768, "HTTP disagreement")
        if row["ids"] is not None:
            require(len(row["ids"])==row["completion_tokens"], "incomplete IDs")
    return rows

def confirm_hot(path, rows, native=0):
    root = path/"prefix"
    scheduler = lines(root/"scheduler.jsonl")[native:]
    require(len(scheduler)==len(rows)+1 and scheduler[0]["mode"]=="cold", "expected one warmup")
    cold = sha(scheduler[0]["request_id"].encode())
    hits = set()
    for row in rows:
        base = re.escape(row["response_id"])
        found, = [r for r in scheduler if re.fullmatch(base+r"-0(?:-[a-fA-F0-9]{8})?",r["request_id"])]
        require(found["mode"]=="hot" and found["num_computed_tokens"]==16384
                and found["prefix_sha"]==KEY, "not a verified hit")
        hits.add(sha(found["request_id"].encode()))
    require(len(hits)==len(rows) and hits=={f.name for f in (root/"tickets").iterdir()} and
            all((root/"tickets"/t).read_text().strip()==KEY for t in hits), "ticket mismatch")
    for rank in range(4):
        log = lines(root/f"worker-{rank}.jsonl")
        pub, = [r for r in log if r["event"]=="publish"]
        check, = [r for r in log if r["event"]=="readback"]
        require(all(r["rank"]==rank for r in log) and pub["prefix"]==KEY and pub["request"]==cold
                and check["checked"]==128 and check["request"] in hits, "invalid state")
        restored = []
        for r in log:
            if r["event"]=="restore":
                require((r["prefix"],r["tokens"],r["kv"],r["recurrent"],r["conv"])==
                        (KEY,16384,16,48,48), "coverage")
                restored.extend(r["requests"])
        require(Counter(restored)==Counter(list(hits)), "not restored on all ranks")


def check(a, b, wheel, base, mode=None):
    L, no_wheel = service(a,"A")
    R, installed = service(b,"B")
    require(mode in (None, Path("hot-only")), "unrecognized mode")
    if mode:
        from derive_prefix_hot import derive, DEV2
        require(R["launcher"]==sha(derive(base).encode()) and installed==DEV2, "hot-only launcher")
        R = dict(R, launcher=L["launcher"])
    require(L==R and not no_wheel and installed==sha(wheel.read_bytes()) and not (a/"prefix").exists(),
            "control or wheel mismatch")
    for key,name in (("manifest","manifest.json"),("inputs","active.json"),("data","data.json"),
                     ("ensemble","127.json"),("active","prefix_active_check.py"),
                     ("client","prefix_quality.py"),("launcher","prefix_quality_service.py")):
        require(L[key]==sha((base/name).read_bytes()),"changed "+name)
    with ZipFile(wheel) as z:
        code = sha(z.read("hypic_prefix/boundary.py"))
    if mode:
        result = initial_events(b,code,"pre-challenge")
        require(not (b/"quality").exists(), "unexpected second protocol")
    else:
        proxy = score(a/"quality",b/"quality")
        expected, *_ = prepare(base/"data.json",base/"127.json","qwen38-27b",16,3)
        require(expected==read_run(a/"quality")[0], "client/source mismatch")
        target, = proxy["candidates"]
        require(target["observed_prompt_tokens"]==target["expected_prompt_tokens"]==2967281,
                "tokenizer or template changed")
        result = initial_events(b,code,"natural")
        result.update(observed_tokens=target["observed_prompt_tokens"], proxy=target["scores"])
    fixture = read(base/"active.json")
    left, right = [inspect_responses(path, fixture) for path in (a,b)]
    confirm_hot(b,right,result["native"])
    trials = []
    for x,y in zip(left,right):
        require(x["request_sha256"]==y["request_sha256"],"unmatched pair")
        ids = x["ids"] and y["ids"]
        same = x["ids"]==y["ids"] if ids else None
        first = None
        if ids and not same:
            first = next((i for i,(l,r) in enumerate(zip(x["ids"],y["ids"]),1) if l!=r),
                         min(len(x["ids"]),len(y["ids"]))+1)
        trials.append(dict(index=x["index"], A=x["correct"], B=y["correct"],
                           same_option=x["prediction"]==y["prediction"],
                           same_text=x["text_sha256"]==y["text_sha256"],
                           same_ids=same,first_difference=first,
                           tokens=[x["completion_tokens"],y["completion_tokens"]]))
    return dict(**result, hits_per_rank=8, wheel=installed, stress_only=trials)


if __name__=="__main__":
    print(json.dumps(check(*map(Path,sys.argv[1:])),allow_nan=False))

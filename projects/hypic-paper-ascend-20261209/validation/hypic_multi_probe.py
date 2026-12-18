"""Match two HTTP runs, then join response_id against scheduler/worker logs separately.

The 22 altered LongBench questions, synthetic retrieval trials and short prompt
are separate diagnostics. No HTTP-only observation constitutes proof of a hit.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import struct
import sys
import time

from prefix_longbench import CHAT
from prefix_quality import encode, prepare, require, save, sha


INSTRUCTION = ("\nAnswer with exactly one capital letter, A, B, C, or D. "
               "Do not give reasoning or punctuation.")
# All records place the answer inside the cached segment, not in the query.
DOCS = {"A": (4096, "ivory"), "B": (8192, "indigo"), "C": (2048, "amber")}
OPTIONS = ("amber", "indigo", "jade", "ivory")
# First entry into each slot, reuse, eviction and immediate re-admission.
SERIAL = [("A", 128, "cold"), ("A", 537, "hot"), ("B", 128, "cold"),
          ("A", 997, "hot"), ("C", 128, "cold"), ("A", 291, "hot"),
          ("B", 128, "cold"), ("B", 779, "hot")]
MIXED = [("A", 331, "hot"), ("B", 755, "hot"), ("A", 823, "hot"), ("B", 193, "hot")]
GROUPS = ("warmup", "choice", "short", "retrieval")


def prefix_sha(ids):
    return sha(struct.pack(f"<{len(ids)}I", *ids)) if ids else None


def body(model, ids, cap):
    return encode(dict(model=model, prompt=ids, max_tokens=cap, seed=0, temperature=0,
                       stream=False, ignore_eos=False, return_token_ids=True))


def retrieval(tokenize):
    start, end = CHAT.split("{}")
    filler = tokenize("Unused archive row.\n")
    newline = tokenize("\n")
    require(len(newline)==1 and filler, "unexpected tokenizer for padding")

    def pad(n):
        require(n>=0, "question no longer fits")
        q, r = divmod(n, len(filler))
        return filler*q + newline*r

    docs = {}
    for key, (size, word) in DOCS.items():
        head = tokenize(start+f"Read archive {key}. Only its signed record is authoritative.\n")
        fact = tokenize(f"\nSigned record: The dispatch color is {word}.\n")
        docs[key] = head + pad(size-len(head)-len(fact)) + fact
    for step, (key, extra, mode) in enumerate(SERIAL+MIXED):
        size, word = DOCS[key]
        offset = step % 4
        options = OPTIONS[offset:]+OPTIONS[:offset]
        choices = " ".join(f"({label}) {opt}" for label,opt in zip("ABCD",options))
        query = tokenize(f"\nWhat dispatch color does the signed record specify?\n{choices}"
                         + INSTRUCTION + end)
        ids = docs[key] + pad(extra-len(query)) + query
        answer = "ABCD"[options.index(word)]
        wave = f"serial-{step}" if step < len(SERIAL) else "mixed"
        yield wave, key+str(step), ids, answer, mode, size


def build(args):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_truncation()
    tok.no_padding()

    def tokenize(text):
        return tok.encode(text, add_special_tokens=False).ids

    source, _, bodies = prepare(args.data, args.ensemble, args.model, 16, 3)
    warm = json.loads(args.manifest.read_bytes())["prompts"][0]
    require(len(warm)==32768 and len(source["cases"])==127, "wrong choice fixture")
    cases, requests = [], []

    def add(group, wave, name, ids, ref, mode, size):
        cap = {"warmup":1, "choice":1024}.get(group,32)
        raw = body(args.model, ids, cap)
        cases.append(dict(index=len(cases),group=group,wave=wave,name=name,reference=ref,
                          prompt_tokens=len(ids),max_tokens=cap,expected_mode=mode,
                          prefix_tokens=size,prefix_sha=prefix_sha(ids[:size]),request_sha256=sha(raw)))
        requests.append(raw)

    add("warmup","warmup","warmup",warm,None,"cold",16384)
    choice_ids = []
    for case, raw in zip(source["cases"], bodies):
        pre, marker, _ = json.loads(raw)["messages"][0]["content"].rpartition("Let’s think step by step.")
        require(marker and "(D)" in pre, "unexpected AIS template")
        tail = tokenize(CHAT.format(pre.rstrip()+INSTRUCTION))
        if 0 < len(tail) <= 16384:
            choice_ids.append(case["index"])
            add("choice","choice",str(case["index"]),warm[:-len(tail)]+tail,
                case["reference"],"hot",16384)
    require(choice_ids==[6,9,13,15,18,19,27,30,39,41,46,47,55,66,77,83,88,95,101,107,117,118],
            "22-question selection changed")
    brief = tokenize(CHAT.format("Which is larger? (A) 4 (B) 9 (C) 2 (D) 1"+INSTRUCTION))
    require(len(brief)<1024, "short input too long")
    add("short","short","short",brief,"B","native",0)
    for wave, name, ids, answer, mode, size in retrieval(tokenize):
        add("retrieval",wave,name,ids,answer,mode,size)
    params = dict(schema="hypic-multi-probe/v1", model=args.model, cases=cases, concurrency=8,
                  client_sha256=sha(Path(__file__).read_bytes()),manifest_sha256=sha(args.manifest.read_bytes()),
                  tokenizer_sha256=sha(args.tokenizer.read_bytes()),
                  source={k:v for k,v in source.items() if k.endswith("_sha256")})
    return params, requests


def parse(case, raw):
    reply = json.loads(raw)
    require(not reply.get("error") and isinstance(reply.get("id"),str) and reply["id"], "response ID")
    out, = reply["choices"]
    usage = reply["usage"]
    require(usage["prompt_tokens"]==case["prompt_tokens"], "prompt changed")
    ids = out["token_ids"]
    require(isinstance(ids,list) and len(ids)==usage["completion_tokens"] and
            0<len(ids)<=case["max_tokens"] and all(type(t) is int and t>=0 for t in ids), "missing IDs")
    finish = out["finish_reason"]
    require(finish=="stop" or (finish=="length" and len(ids)==case["max_tokens"]), "abnormal finish")
    text = out["text"]
    answer = text.strip() if finish=="stop" and re.fullmatch("[ABCD]",text.strip()) else None
    return dict(case,response_id=reply["id"],response_sha256=sha(raw),finish=finish,ids=ids,
                text_sha256=sha(text.encode()),prediction=answer,completion_tokens=len(ids),
                correct=answer==case["reference"] if case["reference"] else None)


def send(port, root, case, raw):
    stem = f'{case["index"]:03d}'
    with (root/(stem+".request")).open("xb") as file:
        file.write(raw)
    conn = HTTPConnection("127.0.0.1",port,timeout=900)
    try:
        start = time.monotonic_ns()
        conn.request("POST","/v1/completions",raw,{"Content-Type":"application/json"})
        with conn.getresponse() as res:
            payload = res.read()
            end = time.monotonic_ns()
            with (root/(stem+".body")).open("xb") as file:
                file.write(payload)
            require(res.status==200, stem+" HTTP "+str(res.status))
    finally:
        conn.close()
    return dict(parse(case,payload),start_ns=start,end_ns=end,status=200)


def summary(rows):
    groups = {}
    for group in GROUPS:
        items = [r for r in rows if r["group"]==group]
        require(items, "empty group")
        correct = None if group=="warmup" else sum(x["correct"] for x in items)
        groups[group] = dict(n=len(items),correct=correct,
                             accuracy_pct=None if correct is None else 100*correct/len(items),
                             unparsed=sum(r["prediction"] is None for r in items),
                             truncated=sum(r["finish"]=="length" for r in items),
                             prompt_tokens=sum(r["prompt_tokens"] for r in items),
                             completion_tokens=sum(r["completion_tokens"] for r in items))
    return groups


def run(args):
    matched = re.fullmatch(r"http://127\.0\.0\.1:(\d{1,5})/?",args.url)
    require(matched and 0<int(matched[1])<65536, "expected loopback URL")
    config, requests = build(args)
    root = args.output
    root.mkdir(mode=0o700)
    save(root/"config.json",config)
    cases = config["cases"]
    rows = []
    with (root/"details.jsonl").open("xb") as file, ThreadPoolExecutor(max_workers=8) as pool:
        for wave in dict.fromkeys(c["wave"] for c in cases):
            jobs = [pool.submit(send,int(matched[1]),root,c,requests[c["index"]])
                    for c in cases if c["wave"]==wave]
            for job in as_completed(jobs):
                row = job.result()
                file.write(encode(row)+b"\n")
                file.flush()
                rows.append(row)
            print(wave,len(rows),file=sys.stderr,flush=True)
    require(len({r["response_id"] for r in rows})==len(rows),"duplicate HTTP responses")
    result = summary(rows)
    save(root/"summary.json",result)
    return result


def audit(root):
    cfg = json.loads((root/"config.json").read_bytes())
    require(cfg["schema"]=="hypic-multi-probe/v1", "unknown protocol")
    rows = [json.loads(l) for l in (root/"details.jsonl").read_bytes().splitlines()]
    rows.sort(key=lambda r:r["index"])
    cases = cfg["cases"]
    require(len(cases)==len(rows)==len({r["response_id"] for r in rows}), "incomplete receipts")
    previous, gate, deadline = None, 0, 0
    for i,(row,case) in enumerate(zip(rows,cases)):
        stem = f"{i:03d}"
        request = (root/(stem+".request")).read_bytes()
        ids = json.loads(request)["prompt"]
        require(i==case["index"] and sha(request)==case["request_sha256"] and
                len(ids)==case["prompt_tokens"] and prefix_sha(ids[:case["prefix_tokens"]])==case["prefix_sha"]
                and body(cfg["model"],ids,case["max_tokens"])==request,"different request")
        expected = parse(case,(root/(stem+".body")).read_bytes())
        begin,end = row["start_ns"],row["end_ns"]
        require(begin<=end and dict(expected,start_ns=begin,end_ns=end,status=200)==row,"receipt mismatch")
        if previous!=case["wave"]:
            previous, gate = case["wave"],deadline
        require(begin>=gate, "overlapping waves")
        deadline = max(deadline,end)
    require(summary(rows)==json.loads((root/"summary.json").read_bytes()), "different summary")
    return cfg,rows


def compare(left,right):
    result = {}
    for group in GROUPS:
        pairs = [(a,b) for a,b in zip(left,right) if a["group"]==group]
        require(all(a["request_sha256"]==b["request_sha256"] for a,b in pairs),"pair mismatch")
        x,y = (summary(rows)[group]["correct"] for rows in (left,right))
        n = len(pairs)
        mismatches = []
        for a,b in pairs:
            if a["ids"]!=b["ids"] or a["finish"]!=b["finish"]:
                first = next((i for i,(l,r) in enumerate(zip(a["ids"],b["ids"]),1) if l!=r),
                             min(len(a["ids"]),len(b["ids"]))+1) if a["ids"]!=b["ids"] else None
                mismatches.append(dict(index=a["index"],name=a["name"],first_difference=first))
        result[group] = dict(n=n,A_correct=x,B_correct=y,ids_and_finish_equal=n-len(mismatches),
                             mismatches=mismatches,loss_pp=None if x is None else 100*(x-y)/n,
                             relative_loss_pct=100*(x-y)/x if x else None)
    return result


def score(a,b):
    ca,left = audit(a)
    cb,right = audit(b)
    require(ca==cb and {r["response_id"] for r in left}.isdisjoint(r["response_id"] for r in right),
            "different fixtures or reused HTTP responses")
    return dict(groups=compare(left,right),A=summary(left),B=summary(right),worker_hits="unverified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    job = modes.add_parser("run")
    job.add_argument("--url",required=True)
    job.add_argument("--model",default="qwen38-27b")
    for option in ("data","ensemble","manifest","tokenizer","output"):
        job.add_argument("--"+option,type=Path,required=True)
    pair = modes.add_parser("score")
    pair.add_argument("a",type=Path)
    pair.add_argument("b",type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args) if args.action=="run" else score(args.a,args.b),allow_nan=False))


if __name__=="__main__":
    main()

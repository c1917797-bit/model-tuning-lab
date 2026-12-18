"""Separate activation stress test. Never include these altered inputs in LongBench scores."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
import json
import sys
import urllib.parse
from prefix_quality import ais, encode, prepare, require, save, sha

HERE = Path(__file__).resolve().parent
MODEL = "qwen38-27b"
FILE = HERE/"active.json"


def build():
    from tokenizers import Tokenizer
    from prefix_longbench import CHAT
    tok = Tokenizer.from_file(str(HERE/"model/tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    config, _, bodies = prepare(HERE/"data.json", HERE/"127.json", MODEL, 16, 3)
    warm = json.loads((HERE/"manifest.json").read_bytes())["prompts"][0]
    cases = []
    for case, body in zip(config["cases"], bodies):
        prompt = json.loads(body)["messages"][0]["content"]
        ids = tok.encode(CHAT.format(prompt), add_special_tokens=False).ids
        cases.append((len(ids), case["index"], ids, case["reference"]))
    chosen = sorted(cases)[:8]
    require(len(warm)==32768 and chosen[-1][0]<=16384, "insufficient shared prefix")
    rows = [dict(index=i, prompt=warm[:-n]+ids, reference=ref, chat_tokens=n)
            for n,i,ids,ref in chosen]
    save(FILE, dict(warm=warm, rows=rows))
    print("diagnostic",[(r["index"],r["chat_tokens"]) for r in rows],sha(FILE.read_bytes()))


def run(url, folder):
    target = urllib.parse.urlsplit(url)
    require(target.hostname=="127.0.0.1" and target.port, "loopback")
    folder.mkdir()
    tests = json.loads(FILE.read_bytes())

    def send(item):
        warmup = item["index"] < 0
        body = encode(dict(model=MODEL, prompt=item["prompt"], max_tokens=1 if warmup else 1024,
                           seed=0, temperature=0, stream=False, ignore_eos=False, return_token_ids=True))
        conn = HTTPConnection("127.0.0.1",target.port,timeout=600)
        try:
            conn.request("POST","/v1/completions",body,{"Content-Type":"application/json"})
            with conn.getresponse() as res:
                raw = res.read()
                with (folder/(str(item["index"])+".body")).open("xb") as f:
                    f.write(raw)
                require(res.status==200,"HTTP "+str(res.status))
        finally:
            conn.close()
        reply = json.loads(raw)
        out, = reply["choices"]
        usage = reply["usage"]
        require(usage["prompt_tokens"]==32768 and usage["completion_tokens"]>0 and
                out["finish_reason"] in ("stop","length"),"invalid response")
        if warmup:
            return
        answer, ok = ais.score_case("longbenchv2",out["text"],item["reference"])
        return dict(index=item["index"], request_sha256=sha(body), response_id=reply["id"],
                    prediction=answer, correct=ok, completion_tokens=usage["completion_tokens"],
                    ids=out.get("token_ids"), finish=out["finish_reason"], text_sha256=sha(out["text"].encode()))

    send(dict(index=-1,prompt=tests["warm"]))
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(send,tests["rows"]))
    save(folder/"results.json",rows)
    print("stress only",len(rows),sum(int(r["correct"]) for r in rows))


if __name__=="__main__":
    if sys.argv[1:] == ["build"]:
        build()
    elif sys.argv[1]=="run":
        run(sys.argv[2],Path(sys.argv[3]))
    else:
        raise SystemExit("use build or run URL DIR")

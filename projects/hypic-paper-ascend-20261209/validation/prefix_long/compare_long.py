"""Private on-host long response comparators. No prompt or text in stdout."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
from pathlib import Path
import json
import sys
import urllib.parse


def test(valid,msg):
    if not valid:
        raise ValueError(msg)


def protocol():
    src=Path(__file__).with_name("active.json").read_bytes()
    test(sha256(src).hexdigest()=="22e701f019a144c625000737c47bf3200c391bbd87667828aab24c891572ac90","fixture")
    rows=json.loads(src)["rows"]
    test(len(rows)==8 and all(len(r["prompt"])==32768 for r in rows),"eight prompts")
    return rows


def run(url,folder,arm):
    target=urllib.parse.urlsplit(url)
    test(target.hostname=="127.0.0.1" and target.port,"loopback")
    rows=protocol()
    folder.mkdir()
    def send(item,phase):
        idx=item["index"]
        key=f"{phase}-{idx}"
        msg=dict(model="qwen38-27b",prompt=item["prompt"],max_tokens=1024,seed=0,
                 temperature=0,stream=False,ignore_eos=False,return_token_ids=True)
        if phase=="full":
            msg["cache_salt"]="hypic-diagnostic-bypass"
        raw=json.dumps(msg,separators=(",",":")).encode()
        with (folder/(key+".request")).open("xb") as f:
            f.write(raw)
        conn=HTTPConnection("127.0.0.1",target.port,timeout=610)
        try:
            conn.request("POST","/v1/completions",raw,{"Content-Type":"application/json"})
            with conn.getresponse() as res:
                body=res.read()
                with (folder/(key+".body")).open("xb") as f:
                    f.write(body)
                test(res.status==200,"HTTP "+str(res.status))
        finally:
            conn.close()
        obj=json.loads(body)
        output,=obj["choices"]
        ids=output["token_ids"]
        test(obj["usage"]["prompt_tokens"]==32768 and len(ids)==obj["usage"]["completion_tokens"]>0
             and output["finish_reason"] in ("length","stop"),"incomplete")
        print(key,len(ids),output["finish_reason"],flush=True)
    q,=[r for r in rows if r["index"]==30]
    for phase in (("full","cold","hot") if arm=="B" else ("split",)):
        send(q,phase)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda row:send(row,"wave"),rows))
    (folder/"complete").touch(exist_ok=False)


if __name__=="__main__":
    if len(sys.argv)==1:
        print(len(protocol()))
    else:
        run(sys.argv[1],Path(sys.argv[2]),sys.argv[3])

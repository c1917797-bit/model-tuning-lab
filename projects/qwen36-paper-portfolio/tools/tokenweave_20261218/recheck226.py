"""Apply the portable SSE reader to 12 existing yyp services. No NPU requests."""
from pathlib import Path
import math
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import q38_weave_bench as bench
from recipe222 import PINS, PARAMS, digest, read, check


def inspect(root):
    check(bench.PARAMS==PARAMS,"request parameters")
    result={}
    for k,pin in PINS.items():
        path=root/"tw202-pairs.byqoKWRE"/f"report{k}.json"
        check(digest(path)==pin,"source")
        report=read(path)
        services=[]
        for pair in report["pairs"]:
            for arm,run,role in zip("AB",pair,("native","candidate"),strict=True):
                client=root/run["owner"]/role/"client"
                check(run["arm"]==arm and digest(client/"CLIENT_RESULT.json")==run["client_sha256"],"service")
                record=read(client/"CLIENT_RESULT.json")
                rows=[]
                requests=[]
                for i,item in enumerate(record["warmups"]+record["measured"]):
                    folder=client/item["key"]
                    rec=read(folder/"receipt.json")
                    body=read(folder/"request.json")
                    wire=(folder/"response.sse").read_bytes()
                    check(digest(folder/"request.json")==rec["request_sha256"] and
                          digest(folder/"response.sse")==rec["sse_sha256"] and
                          rec["http_status"]==200 and item["ok"] and not rec["error"],"raw")
                    payload=bench.packet(body["prompt"],k*1024)
                    check(json.loads(payload)==body,"reconstructed body")
                    requests.append(bench.sha256(payload).hexdigest())
                    times=dict(start=rec["submit_ns"],end=rec["done_ns"],
                               tokens=[x["received_ns"] for x in rec["events"] if x["token_ids"]])
                    row=bench.sample(wire,times,k*1024,i>=2)
                    check(row["response_id"]==rec["response_id"] and
                          row["output_sha256"]==bench.sha256(bench.encode(rec["output_token_ids"])).hexdigest(),"ids")
                    rows.append(row)
                metrics=bench.result(rows,record["release_ns"])
                check(metrics["apc_hit_tokens"]==run["apc_hit_tokens"] and all(
                    math.isclose(metrics[m],run["metrics"][m],rel_tol=1e-12)
                    for m in ["wall_ns",*bench.METRICS]),"timing")
                services.append((dict(round=run["round"],arm=arm,length=k*1024,requests=requests),rows,metrics))
        merged=bench.compare(services)
        exact=[p["free_exact_of_32"] for p in merged["pairs"]]
        check(exact==[r["measured_exact"] for r in report["free_schedule"]] and
              math.isclose(merged["median_improvement_pct"]["output_tok_s"],report["median_gain_pct"],
                           rel_tol=1e-12),"pair audit")
        result[str(k)]=dict(requests=204,exact=exact,median_pct=merged["median_improvement_pct"])
    return result


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1])),sort_keys=True,allow_nan=False))

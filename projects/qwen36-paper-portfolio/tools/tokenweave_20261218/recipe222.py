"""Check the published service recipe against all 12 closed runs. No service is started."""
import json
from pathlib import Path
import math
import shlex
import sys
import zipfile

from q64_audit import check, digest, read
from score157 import metrics, three

PINS = {32:"fe15c4735955e292d0f95063eb22697c121ae466440c30e47d62ca04224bf0e8",
        64:"6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c"}
WHEEL = "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"
BASE = "ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model"
PARAMS = dict(ignore_eos=True, max_tokens=512, min_tokens=512, model="qwen38-27b", n=1,
              return_token_ids=True, seed=0, stream=True, stream_options={"include_usage":True},
              temperature=0, top_p=1)


def recipe(text, limit, port):
    # Parse the documented argv as data. Never execute the report.
    check(text.count('vllm serve "$MODEL"') == 1, "unique recipe")
    body = text.split('vllm serve "$MODEL"',1)[1].split("\n```",1)[0]
    return shlex.split(body.replace("\\\n"," ").replace("$LIMIT",str(limit)).replace("$PORT",str(port)))


def request(folder, key, k, row):
    body = read(folder/"request.json")
    prompt = body.pop("prompt")
    check(body == PARAMS and len(prompt) == k*1024 and all(type(t) is int for t in prompt), "input")
    r = read(folder/"receipt.json")
    check(r["request_sha256"] == digest(folder/"request.json") and r["sse_sha256"] == digest(folder/"response.sse")
          and r["http_status"] == 200 and not r["error"] and row["ok"] and not row["error"]
          and row["key"] == key == r["key"] and row["output_tokens"] == 512
          and r["finish_reasons"] == ["length"] and len(r["output_token_ids"]) == 512, "wire")
    for field in ("submit_ns","done_ns","response_id"):
        check(row[field] == r[field], "identity")
    events = [e for e in r["events"] if e["token_ids"]]
    ns = [e["received_ns"] for e in events]
    check([t for e in events for t in e["token_ids"]] == r["output_token_ids"] and
          sorted(ns) == ns and r["submit_ns"] < ns[0] <= ns[-1] <= r["done_ns"], "stream clock")
    usage, = r["usage"]
    check(usage["completion_tokens"] == 512 and usage["prompt_tokens"] == k*1024, "usage")
    return (dict(row,ttft_ns=ns[0]-r["submit_ns"],tpot_ns=(ns[-1]-ns[0])/511),
            r["request_sha256"],r["output_token_ids"],usage["prompt_tokens_details"]["cached_tokens"])


def inspect(root, project):
    text = (project/"reports/Q38_WEAVE_VALIDATION.md").read_text(encoding="utf-8")
    check(text.count("\n```json\n") == 1 and
          json.loads(text.split("\n```json\n",1)[1].split("\n```",1)[0]) == PARAMS, "documented payload")
    check(("export VLLM_PLUGINS="+BASE+"\n") in text and
          'B) export VLLM_PLUGINS="$VLLM_PLUGINS,q38_weave"' in text, "plugin list")
    bundle = project/"plugin/q38_weave"
    wheel = bundle/"wheels/q38_weave-0.2.0-py3-none-any.whl"
    check(digest(wheel) == WHEEL, "release")
    with zipfile.ZipFile(wheel) as z:
        names = {name for name in z.namelist() if name.endswith(".py")}
        check(names and names == {str(p.relative_to(bundle/"src")).replace(chr(92),"/")
                                  for p in (bundle/"src/q38_weave").rglob("*.py")}, "module inventory")
        files = {name:z.read(name) for name in names}
    # The current checkout can contain the 0.2.1 candidate. Validate the
    # historical sources at their recorded revision, never against a new build.
    if not all((bundle/"src"/name).read_bytes() == data for name,data in files.items()):
        import subprocess
        historical = "c4a9f52102facc1d0fc91fe451677f281dfe23d6"
        for name,data in files.items():
            ref = historical+":projects/qwen36-paper-portfolio/plugin/q38_weave/src/"+name
            check(subprocess.check_output(["git","show",ref], cwd=project) == data,
                  "archived 0.2.0 source drift")
        current = bundle/"wheels/q38_weave-0.2.1-py3-none-any.whl"
        check(digest(current) == "fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93", "candidate release")
        with zipfile.ZipFile(current) as candidate:
            check(all((bundle/"src"/name).read_bytes() == candidate.read(name) for name in names),
                  "candidate source drift")
    result = {}
    seen = set()
    for k,pin in PINS.items():
        path = root/"tw202-pairs.byqoKWRE"/f"report{k}.json"
        check(digest(path) == pin, "sealed measurements")
        report = read(path)
        timing = three(report["pairs"], unified=True)
        check(timing["profile"] == k and timing["throughput_threshold"] == report["throughput_threshold"]
              and timing["median_gain_pct"] == report["median_gain_pct"], "three paired rounds")
        baseline = None
        trials = []
        for pair, free in zip(report["pairs"],report["free_schedule"],strict=True):
            streams = []
            for run, role in zip(pair,("native","candidate"),strict=True):
                owner = run["owner"]
                check(Path(owner).name == owner and owner not in seen, "unique owner")
                seen.add(owner)
                home = root/owner/role
                entry = read(home/"ENTRY_PLAN.json")
                slot = entry["slot"]
                argv = entry["argv"]
                port = entry["port"]
                check(entry["profiling"] is False and slot["arm"] == run["arm"] and slot["profile"] == k
                      and slot["round"] == run["round"] and Path(argv[1]).name == "vllm" and argv[2] == "serve"
                      and argv[4:] == recipe(text,k*1024+512,port), "actual vs documented CLI")
                env = slot["plugin_env"]
                if role == "native":
                    check(not env and slot["wheel"] is None, "native")
                else:
                    check(set(env) == {"PYTHONPATH","VLLM_PLUGINS","Q38_WEAVE_DIR","Q38_WEAVE_MODE"}
                          and env["VLLM_PLUGINS"] == BASE+",q38_weave" and env["Q38_WEAVE_MODE"] == "measure"
                          and slot["wheel"]["sha256"] == WHEEL == digest(slot["wheel"]["path"]), "plugin")
                    check(all((Path(env["PYTHONPATH"])/name).read_bytes() == data
                              for name,data in files.items()), "staged modules")
                client = home/"client"
                check(digest(client/"CLIENT_RESULT.json") == run["client_sha256"], "client")
                raw = read(client/"CLIENT_RESULT.json")
                keys = ["warmup-00","warmup-01"]+[f"request-{i:02d}" for i in range(32)]
                check(len(raw["warmups"]) == 2 and raw["concurrency"] == 32 and not raw["error"], "batch")
                rows = [request(client/key,key,k,z) for key,z in
                        zip(keys,raw["warmups"]+raw["measured"],strict=True)]
                identity = (argv[:4], [x[1] for x in rows])
                if baseline is None:
                    baseline = identity
                check(identity == baseline, "request or model drift")
                m = metrics([x[0] for x in rows],raw["release_ns"])
                for key in ("wall_ns","output_tok_s","ttft_ms","tpot_ms","e2e_ms"):
                    check(math.isclose(m[key],run["metrics"][key],rel_tol=1e-12), key)
                check(run["apc_hit_tokens"] == sum(x[3] for x in rows[2:]), "APC")
                streams.append([x[2] for x in rows[2:]])
            exact = sum(a == b for a,b in zip(*streams,strict=True))
            check(exact == free["measured_exact"], "free schedule")
            trials.append(exact)
        result[str(k)] = dict(median_gain_pct=timing["median_gain_pct"], timing_pass=timing["throughput_threshold"],
            requests=204, free_exact=trials, input_hash=report["pairs"][0][0]["inputs"])
    check(len(seen) == 12, "owners")
    return dict(profiles=result, services=len(seen), modules=len(files), wheel=WHEEL, accepted=False)


if __name__ == "__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))

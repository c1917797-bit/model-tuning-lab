"""LongBench v2 proxy union. The original 127 IDs and worker hits are unverified.

python -B prefix_quality.py run --url http://127.0.0.1:PORT --model qwen38-27b \
    --data data.json --ensemble ensembler3.json --output FRESH_DIR --rounds 3
python -B prefix_quality.py score A_DIR B_DIR
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from http.client import HTTPConnection, HTTPException, IncompleteRead
import importlib.util
import json
from pathlib import Path
import re
import sys
import time


HERE = Path(__file__).resolve().parent
RULER = HERE.parent / "historical_protocol/hypic_quality_eval.py"
if not RULER.is_file():
    RULER = HERE / "hypic_quality_eval.py"
SPEC = importlib.util.spec_from_file_location("project_ais_ruler", RULER)
ais = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ais)
TASK = "longbenchv2"
SPLITS = ("all", "easy", "hard")
SCOPE = "public_proxy_only"
CHAT = dict(max_tokens=1024, temperature=0, seed=0, ignore_eos=False, stream=False,
            chat_template_kwargs={"enable_thinking": False})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


def save(path, obj):
    with path.open("xb") as f:
        f.write(encode(obj) + b"\n")


def validate(ensemble, ids, data_sha):
    require(len(ids) in (127, 128) and len(ids) == len(set(ids)) and ids == ensemble["union_ids"],
            "expected 127 or 128 ordered union IDs")
    require(ensemble.get("source_sha256", data_sha) == data_sha, "source SHA-256 mismatch")
    prompt_sha = sha(ais.LONGBENCH_PROMPT.encode())
    require(ensemble.get("prompt_sha256", prompt_sha) == prompt_sha, "AIS prompt mismatch")
    seen, used = set(), set()
    for c in ensemble["candidates"]:
        keys = c["ids"]
        chosen = set(keys)
        require(len(chosen) == len(keys) == 127 and [i for i in ids if i in chosen] == keys,
                "expected 127 distinct candidate IDs in source order")
        signature = sha(encode(keys))
        require(c.get("ordered_ids_sha256", signature) == signature and signature not in seen,
                "candidate digest mismatch or duplicate")
        seen.add(signature)
        used.update(chosen)
    require(used == set(ids), "candidate union mismatch")


def prepare(data, ensemble, model, concurrency, rounds):
    require(rounds > 0 and concurrency in (16, 32), "invalid rounds or concurrency")
    source = data.read_bytes()
    data_sha = sha(source)
    raw = ensemble.read_bytes()
    plan = json.loads(raw)
    wanted = set(plan["union_ids"])
    rows = [r for r in json.loads(source) if r["_id"] in wanted]
    validate(plan, [r["_id"] for r in rows], data_sha)
    cases, bodies = [], []
    for index, row in enumerate(rows):
        prompt, ref = ais.build_case(TASK, row)
        require(ref in ("A", "B", "C", "D") and row["difficulty"] in SPLITS[1:], "invalid label")
        body = encode(dict(model=model, messages=[dict(role="user", content=prompt)], **CHAT))
        cases.append(dict(index=index, sample_id=row["_id"], difficulty=row["difficulty"], reference=ref,
                          prompt_sha256=sha(prompt.encode()), request_sha256=sha(body)))
        bodies.append(body)
    config = dict(scope=SCOPE, historical_verified=False, data_sha256=data_sha, ensemble_sha256=sha(raw),
                  scorer_sha256=sha(RULER.read_bytes()), client_sha256=sha(Path(__file__).read_bytes()),
                  prompt_sha256=sha(ais.LONGBENCH_PROMPT.encode()), model=model, chat=CHAT, rounds=rounds,
                  concurrency=concurrency, cases=cases)
    return config, raw, bodies


def parse(case, raw, status, transport_error):
    row = dict(case, status=status, raw_sha256=sha(raw), transport_error=transport_error,
               error=transport_error, response_id=None, prompt_tokens=None, completion_tokens=None,
               cached_tokens=None, cache_observation="unknown", finish_reason=None, natural_stop=False,
               response_text=None, response_sha256=None, prediction=None, correct=None)
    if transport_error:
        return row
    try:
        require(status == 200, f"HTTP {status}")
        reply = json.loads(raw)
        require(not reply.get("error"), "API error")
        row["response_id"] = reply.get("id")
        require(len(reply["choices"]) == 1, "expected one choice")
        choice = reply["choices"][0]
        finish = choice["finish_reason"]
        text = choice["message"]["content"]
        row.update(finish_reason=finish, response_text=text, natural_stop=finish == "stop")
        usage = reply["usage"]
        n, m = usage["prompt_tokens"], usage["completion_tokens"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        row.update(prompt_tokens=n, completion_tokens=m, cached_tokens=cached)
        require(type(n) is int and n > 0 and type(m) is int and 0 < m <= 1024, "invalid usage")
        if cached is not None:
            require(type(cached) is int and 0 <= cached <= n, "invalid cached_tokens")
            row["cache_observation"] = "reported_zero" if cached == 0 else "reported_positive"
        require(isinstance(row["response_id"], str) and row["response_id"], "missing response ID")
        require(finish == "stop" or (finish == "length" and m == 1024), "unexpected finish reason or cap")
        require(isinstance(text, str) and text.strip(), "empty assistant text")
        row["response_sha256"] = sha(text.encode())
        row["prediction"], row["correct"] = ais.score_case(TASK, text, case["reference"])
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        row["error"] = str(exc)
    return row


def send(port, folder, case, body):
    connection = HTTPConnection("127.0.0.1", port, timeout=2400)
    status = error = None
    raw = b""
    start = time.monotonic_ns()
    try:
        connection.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        with connection.getresponse() as resp:
            status = resp.status
            raw = resp.read()
    except (HTTPException, OSError) as exc:
        if isinstance(exc, IncompleteRead):
            raw = exc.partial
        error = f"{type(exc).__name__}: {exc}"
    finally:
        end = time.monotonic_ns()
        connection.close()
    with (folder / f"{case['index']:03d}.body").open("xb") as f:
        f.write(raw)
    return dict(parse(case, raw, status, error), start_ns=start, end_ns=end)


def summarize(rows):
    valid = [r for r in rows if r["error"] is None]
    correct = sum(r["correct"] for r in valid)
    return dict(n=len(rows), errors=len(rows) - len(valid), correct=correct,
                accuracy_pct=100 * correct / len(rows) if len(valid) == len(rows) else None,
                natural_stops=sum(r["natural_stop"] for r in valid),
                truncated=sum(r["finish_reason"] == "length" for r in valid),
                unparsed=sum(not r["prediction"] for r in valid),
                cache={k: sum(r["cache_observation"] == k for r in rows)
                       for k in ("reported_zero", "reported_positive", "unknown")})


def phases(rounds):
    return ["smoke"] + [f"round-{i:02d}" for i in range(1, rounds + 1)]


def run(url, model, data, ensemble, output, rounds, concurrency):
    match = re.fullmatch(r"http://127\.0\.0\.1:([0-9]{1,5})/?", url)
    require(match and 1 <= int(match[1]) <= 65535, "expected loopback service URL")
    config, raw, bodies = prepare(data, ensemble, model, concurrency, rounds)
    output.mkdir()
    save(output / "config.json", dict(config, url=url))
    with (output / "ensemble.json").open("xb") as f:
        f.write(raw)
    summary = {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for phase in phases(rounds):
            folder = output / phase
            folder.mkdir()
            cases = config["cases"][:2] if phase == "smoke" else config["cases"]
            rows = []
            with (folder / "details.jsonl").open("xb") as f:
                jobs = [pool.submit(send, int(match[1]), folder, case, body)
                        for case, body in zip(cases, bodies)]
                for future in as_completed(jobs):
                    row = future.result()
                    f.write(encode(row) + b"\n")
                    f.flush()
                    rows.append(row)
                    if row["error"] or len(rows) % 16 == 0:
                        print(phase, len(rows), row["index"], row["error"], file=sys.stderr, flush=True)
            metrics = summarize(rows)
            print(phase, json.dumps(metrics), file=sys.stderr, flush=True)
            summary[phase] = metrics
            if metrics["errors"]:
                break
    save(output / "summary.json", summary)
    print(json.dumps(summary))
    return int(any(s["errors"] for s in summary.values()))


def read_run(root):
    config = json.loads((root / "config.json").read_bytes())
    config.pop("url")
    require(config["scope"] == SCOPE and not config["historical_verified"] and config["chat"] == CHAT
            and config["rounds"] == 3 and config["concurrency"] in (16, 32), "protocol mismatch")
    require(config["scorer_sha256"] == sha(RULER.read_bytes()) and config["prompt_sha256"] ==
            sha(ais.LONGBENCH_PROMPT.encode()), "scorer or template changed")
    raw = (root / "ensemble.json").read_bytes()
    require(sha(raw) == config["ensemble_sha256"], "ensemble changed")
    plan = json.loads(raw)
    cases = config["cases"]
    validate(plan, [c["sample_id"] for c in cases], config["data_sha256"])
    summary = json.loads((root / "summary.json").read_bytes())
    records, seen, lengths = [], set(), {}
    for name in phases(3):
        folder = root / name
        expected = cases[:2] if name == "smoke" else cases
        rows = [json.loads(line) for line in (folder / "details.jsonl").read_bytes().splitlines()]
        require(len(rows) == len(expected), f"{folder}: incomplete phase")
        rows.sort(key=lambda r: r["index"])
        by_id = {}
        for i, (row, case) in enumerate(zip(rows, expected)):
            where = f"{folder}/{i:03d}"
            require(case["index"] == row["index"] == i and row["error"] is None, f"{where}: failed row")
            require(row.pop("start_ns") <= row.pop("end_ns"), f"{where}: request time")
            body = (folder / f"{i:03d}.body").read_bytes()
            verified = parse(case, body, row["status"], row["transport_error"])
            require(verified == row and verified["error"] is None, f"{where}: receipt mismatch")
            require(row["response_id"] not in seen, f"{where}: duplicate response ID")
            seen.add(row["response_id"])
            key = row["sample_id"]
            require(lengths.setdefault(key, row["prompt_tokens"]) == row["prompt_tokens"], f"{where}: prompt length")
            by_id[key] = row
        require(summary[name] == summarize(rows), f"{folder}: summary changed")
        if name != "smoke":
            records.append(by_id)
    return config, plan, records, lengths, summary


def compare(keys, a, b):
    results = {}
    for split in SPLITS:
        ids = [k for k in keys if split == "all" or a[0][k]["difficulty"] == split]
        require(ids, f"empty group {split}")
        rounds = []
        for left, right in zip(a, b):
            x = sum(left[k]["correct"] for k in ids)
            y = sum(right[k]["correct"] for k in ids)
            rounds.append(dict(A_correct=x, B_correct=y, A_pct=100*x/len(ids), B_pct=100*y/len(ids),
                               loss_pp=100*(x-y)/len(ids), relative_loss_pct=100*(x-y)/x if x else None,
                               right_to_wrong=[k for k in ids if left[k]["correct"] and not right[k]["correct"]],
                               wrong_to_right=[k for k in ids if not left[k]["correct"] and right[k]["correct"]],
                               changed_text=sum(left[k]["response_sha256"] != right[k]["response_sha256"] for k in ids),
                               A_truncated=sum(not left[k]["natural_stop"] for k in ids),
                               B_truncated=sum(not right[k]["natural_stop"] for k in ids)))
        total = len(rounds) * len(ids)
        x = sum(r["A_correct"] for r in rounds)
        y = sum(r["B_correct"] for r in rounds)
        results[split] = dict(n_per_round=len(ids), rounds=rounds, A_mean_pct=100*x/total,
                              B_mean_pct=100*y/total, loss_pp=100*(x-y)/total,
                              relative_loss_pct=100*(x-y)/x if x else None,
                              B_over_A=y/x if x else None,
                              within_1pp=100*(x-y) <= total,
                              within_1pct_relative=100*(x-y) <= x if x else None)
    return results


def ranges(candidates):
    result = {}
    for split in SPLITS:
        result[split] = {}
        for field in ("A_mean_pct", "B_mean_pct", "loss_pp", "relative_loss_pct", "B_over_A"):
            values = [c["scores"][split][field] for c in candidates]
            result[split][field] = None if None in values else dict(min=min(values), max=max(values))
    return result


def score(a, b):
    require(not a.samefile(b), "two distinct directories required")
    ca, plan, left, la, sa = read_run(a)
    cb, _, right, lb, sb = read_run(b)
    require(ca == cb and la == lb, "A/B protocol, source, prompt or usage mismatch")
    require(not {r["response_id"] for run in left for r in run.values()}.intersection(
        r["response_id"] for run in right for r in run.values()), "A/B response IDs overlap")
    candidates = []
    for i, c in enumerate(plan["candidates"]):
        keys = c["ids"]
        candidates.append(dict(index=i, ordered_ids_sha256=sha(encode(keys)),
                               omitted=[k for k in plan["union_ids"] if k not in keys],
                               observed_prompt_tokens=sum(la[k] for k in keys),
                               expected_prompt_tokens=c.get("chat_tokens"), scores=compare(keys, left, right)))
    return dict(scope=SCOPE, historical_verified=False, worker_hits="unverified",
                cache_scope="API usage.prompt_tokens_details.cached_tokens only. Missing is unknown.",
                loss_direction="A minus B. Positive means lower B accuracy.",
                ensemble_sha256=ca["ensemble_sha256"], data_sha256=ca["data_sha256"], model=ca["model"],
                A=sa, B=sb, union=compare(plan["union_ids"], left, right),
                candidates=candidates, candidate_ranges=ranges(candidates))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    job = modes.add_parser("run")
    job.add_argument("--url", required=True)
    job.add_argument("--model", default="qwen38-27b")
    for option in ("data", "ensemble", "output"):
        job.add_argument("--" + option, type=Path, required=True)
    job.add_argument("--rounds", type=int, default=3)
    job.add_argument("--concurrency", type=int, choices=[16, 32], default=16)
    pair = modes.add_parser("score")
    pair.add_argument("a", type=Path)
    pair.add_argument("b", type=Path)
    args = vars(parser.parse_args(argv))
    try:
        if args.pop("mode") == "run":
            return run(**args)
        print(json.dumps(score(**args), allow_nan=False))
        return 0
    except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

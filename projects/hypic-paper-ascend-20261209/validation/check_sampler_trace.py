"""Audit one completed native/ or candidate/ yyp sampler trace, offline.

The five positions are historical probes, not presumed new divergences.
Draft acceptance uses the target sampler outputs, never SSE grouping.
All output positions are one-based; slots and logits row numbers are zero-based.
"""
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from itertools import zip_longest
import argparse
import json
import math
from pathlib import Path
import re
import sys


TARGET = {"request-00": 229, "request-14": 136, "request-17": 352,
          "request-22": 280, "request-23": 40}
KEYS = [f"request-{i:02}" for i in range(32)]
PROMPT = 32768
LIMIT = 512
VOCAB = 248320
SCHEDULE = ("key", "rid", "slot", "start", "done", "offset", "drafts", "length")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def token(value):
    return type(value) is int and 0 <= value < VOCAB


def requests(root):
    prompts, responses, streams = {}, {}, {}
    for key in KEYS:
        folder = root/"client"/key
        raw = json.loads((folder/"receipt.json").read_bytes())
        outputs = raw["output_token_ids"]
        require(raw["key"] == key and raw["http_status"] == 200 and not raw["error"]
                and raw["finish_reasons"] == ["length"] and len(raw["usage"]) == 1
                and len(outputs) == LIMIT and all(map(token, outputs)), f"HTTP receipt {key}")
        usage = raw["usage"][0]
        require(usage["prompt_tokens"] == PROMPT and usage["completion_tokens"] == LIMIT,
                f"HTTP length {key}")
        require(raw["response_id"] and all(e["response_id"] == raw["response_id"]
                                           for e in raw["events"] if e["token_ids"])
                and [t for e in raw["events"] for t in (e["token_ids"] or [])] == outputs,
                f"HTTP event IDs {key}")
        streams[key] = sha256((folder/"response.sse").read_bytes()).hexdigest()
        require(streams[key] == raw["sse_sha256"], f"SSE hash {key}")
        prompts[key] = usage["prompt_tokens_details"]["cached_tokens"]
        require(prompts[key] == 16128, f"APC {key}")
        rid = sha256((raw["response_id"]+"-0").encode()).hexdigest()
        responses[key] = (rid, outputs)
    require(len({rid for rid, _ in responses.values()}) == 32, "duplicate HTTP request")
    return prompts, responses, digest(streams)


def sampler(row, remaining):
    """Trailing pad cells are outside the vocabulary. A rejected draft has no bonus."""
    draft, raw = row["draft"], row["sampled"]
    require(isinstance(draft, list) and len(draft) == row["drafts"] and all(map(token, draft)),
            "draft metadata")
    require(isinstance(raw, list) and raw and all(type(t) is int for t in raw), "sampler shape")
    valid = [t for t in raw if token(t)]
    require(valid and raw[:len(valid)] == valid and all(t == -1 or t >= VOCAB for t in raw[len(valid):]),
            "invalid sampler padding")
    if not draft:
        roles = ["ordinary"]
    elif valid[0] == draft[0]:
        roles = ["accepted_draft", "bonus"]
    else:
        roles = ["rejected_draft_replacement"]
    require(len(valid) == len(roles) or len(valid) == remaining == 1, "inconsistent draft and bonus")
    return valid[:remaining], roles[:remaining], len(valid) > remaining


def scores(row, index):
    count = row["drafts"] + 1
    require(all(len(row[k]) == count for k in ("scores", "top", "ids", "raw_sha")), "logit row count")
    for score, top, ids, raw in zip(row["scores"], row["top"], row["ids"], row["raw_sha"]):
        require(len(score) == len(top) == len(ids) == 2 and len(set(ids)) == 2 and all(map(token, ids))
                and all(math.isfinite(v) for v in score + top) and top[0] >= top[1]
                and max(score) <= top[0] and re.fullmatch("[a-f0-9]{64}", raw), "invalid top-two summary")
    top, ids = row["top"][index], row["ids"][index]
    return dict(logit_row=row["offset"]+index, top2=list(zip(ids, top)), margin=top[0]-top[1],
                scores_historical_A1_B=row["scores"][index], raw_sha=row["raw_sha"][index])


def schedules(records, step, pids):
    require(len(records) == 4 and all(records), f"missing rank at step {step}")
    batch = records[0]["batch"]
    require(type(batch) is int and 1 <= batch <= 32, f"invalid batch at step {step}")
    reference = None
    for rank, record in enumerate(records):
        require(record["step"] == step and record["batch"] == batch == len(record["rows"]),
                f"rank {rank} step or batch mismatch at step {step}")
        pid = record["pid"]
        require(type(pid) is int and pid > 0 and pids.setdefault(rank, pid) == pid, "worker PID changed")
        current = [tuple(row[k] for k in SCHEDULE) for row in record["rows"]]
        if rank:
            require(current == reference, f"rank {rank} schedule differs at step {step}")
        else:
            reference = current
    require(len(set(pids.values())) == 4, "expected four distinct workers")
    return reference


def audit(frames, starts, responses):
    done = dict.fromkeys(KEYS, 0)
    cursor = starts.copy()
    pids, targets = {}, {}
    decisions, events = Counter(), Counter()
    schedule_sha = sha256()
    previous = {}
    for step, records in enumerate(frames, 1):
        schedule = schedules(records, step, pids)
        schedule_sha.update(bytes.fromhex(digest(schedule)))
        events["steps"] += 1
        rows = records[0]["rows"]
        if len(rows) == 32 and all(r["drafts"] == 1 and r["length"] == 2 for r in rows):
            events["mtp1_full_batch_steps"] += 1
        require(len({r["key"] for r in rows}) == len(rows), f"duplicate request at step {step}")
        offset = 0
        for slot, row in enumerate(rows):
            key = row["key"]
            context = f"step {step} slot {slot} {key}"
            require(key in responses and row["rid"] == responses[key][0], "request ID "+context)
            ids = responses[key][1]
            prior = done[key]
            start, length = row["start"], row["length"]
            require(all(type(row[k]) is int for k in SCHEDULE[2:]) and row["drafts"] in (0, 1)
                    and row["slot"] == slot and row["offset"] == offset and length > 0, "row geometry "+context)
            offset += 1 + row["drafts"]
            require(prior == row["done"] < LIMIT and cursor[key] == start,
                    f"continuation {context} expected done/start {prior}/{cursor[key]}, saw {row['done']}/{start}")
            if prior == 0:
                require(row["drafts"] == 0 and start+length <= PROMPT, "prefill "+context)
                cursor[key] = start + length
                if cursor[key] < PROMPT:
                    events["discarded_prefill"] += 1
                    continue
            else:
                require(start == PROMPT + prior - 1 and length == 1 + row["drafts"], "decode "+context)
            try:
                sampled, roles, truncated = sampler(row, LIMIT-prior)
            except ValueError as exc:
                raise ValueError(f"{context}: {exc}") from exc
            require(sampled == ids[prior:prior+len(sampled)], f"HTTP/sampler disagreement {context} after {prior}")
            decisions.update(roles)
            events["truncated_tail"] += int(truncated)
            position = TARGET.get(key)
            if position and prior < position <= prior+len(sampled):
                i = position-prior-1
                info = scores(row, i)
                require(key not in targets, "duplicate probe "+context)
                targets[key] = dict(position=position, token_id=sampled[i], prefix_sha256=digest(ids[:prior+i]),
                                    step=step, slot=slot, batch=len(rows), done=prior, start=start,
                                    role=roles[i], draft=row["draft"], sampled=sampled, index=i,
                                    raw_top1_matches=info["top2"][0][0] == sampled[i],
                                    previous=previous.get(key), **info)
            previous[key] = dict(step=step, slot=slot, batch=len(rows), delivered=len(sampled), role=roles[0])
            done[key] += len(sampled)
            cursor[key] = PROMPT + done[key] - 1
    require(all(n == LIMIT for n in done.values()) and sum(decisions.values()) == 32*LIMIT, "not all 32x512 matched")
    require(events["mtp1_full_batch_steps"] > 0 and set(targets) == set(TARGET), "missing BS32 steps or targets")
    return dict(workers=list(pids.values()), streams=32, matched_tokens=32*LIMIT,
                schedule_sha256=schedule_sha.hexdigest(), events=dict(events), delivered_roles=dict(decisions),
                targets={k: targets[k] for k in TARGET}, diagnostic_only=True, formal_accepted=False)


def check(root):
    root = Path(root)
    starts, responses, stream_hash = requests(root)
    with ExitStack() as stack:
        paths = [root/"trace"/f"rank-{i}.jsonl" for i in range(4)]
        readers = [map(json.loads, stack.enter_context(p.open())) for p in paths]
        report = audit(zip_longest(*readers), starts, responses)
    report.update(run=root.parent.name, arm=root.name, sse_index_sha256=stream_hash)
    return report


def self_test():
    starts = dict.fromkeys(KEYS, 16128)
    responses = {k: (digest(k), list(range(LIMIT))) for k in KEYS}

    def frames(fault=False):
        step = 0

        def emit(rows):
            nonlocal step
            step += 1
            rest = [{k: row[k] for k in SCHEDULE} for row in rows]
            return [dict(step=step, pid=1000+i, batch=len(rows), rows=rows if i == 0 else rest) for i in range(4)]

        for key in KEYS:
            start = starts[key]
            for length in (8064, 8064, 512):
                yield emit([dict(key=key, rid=responses[key][0], slot=0, start=start, done=0, offset=0,
                                 drafts=0, length=length, draft=[], sampled=[0 if length == 512 else 5])])
                start += length
        for n in range(1, LIMIT, 2):
            rows = []
            for i, key in enumerate(KEYS):
                row = dict(key=key, rid=responses[key][0], slot=i, start=PROMPT+n-1, done=n,
                           offset=2*i, drafts=1, length=2, draft=[n], sampled=[n, n+1])
                if key in TARGET and n < TARGET[key] <= n+2:
                    row.update(scores=[[1, 0]]*2, top=[[1, 0]]*2, ids=[[n, 777], [n+1, 777]],
                               raw_sha=[digest(n), digest(n+1)])
                rows.append(row)
            result = emit(rows)
            if fault and n == 1:
                result[3]["rows"][1]["offset"] += 1
            yield result

    report = audit(frames(), starts, responses)
    require(report["matched_tokens"] == 16384 and report["targets"]["request-00"]["role"] == "bonus"
            and report["targets"]["request-14"]["role"] == "accepted_draft"
            and report["events"]["truncated_tail"] == 32, "synthetic trace")
    for pad in (-1, 4294967295):
        row = dict(drafts=1, draft=[200], sampled=[120, pad])
        require(sampler(row, 2) == ([120], ["rejected_draft_replacement"], False), "rejection")
    try:
        audit(frames(fault=True), starts, responses)
    except ValueError as exc:
        require("schedule differs" in str(exc), "unexpected error")
    else:
        raise AssertionError("rank mismatch was not detected")
    print("PASS: synthetic 32x512, TP4, discarded prefill, MTP1 accept/reject/bonus, truncation and rank mismatch")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    try:
        result = check(parser.parse_args().root)
    except (OSError, ValueError, TypeError, IndexError, KeyError) as exc:
        print(json.dumps({"invalid_trace": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

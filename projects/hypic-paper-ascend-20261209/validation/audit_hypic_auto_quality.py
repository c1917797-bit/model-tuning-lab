"""Audit LongBench proxy scoring, observed prefix routes and separate 8-prompt stress checks."""
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import re
import struct
import sys
from zipfile import ZipFile

from audit_prefix_service import lines, read, require, service, sha
from audit_prefix_quality import inspect_responses
from prefix_quality import phases, score

ACTIVE_SHA = "22e701f019a144c625000737c47bf3200c391bbd87667828aab24c891572ac90"
MODES = ("native", "cold", "hot")


def sealed(path):
    """Split append-only traces at the last ordinary QA request."""
    before = read(path/"natural-events.json")
    after = read(path/"challenge-events.json")
    names = {"scheduler.jsonl", *(f"worker-{i}.jsonl" for i in range(4))}
    require(before.keys()==after.keys()==names, "phase log names")
    trace = {}
    for name in sorted(names):
        raw = (path/"prefix"/name).read_bytes()
        chunks = raw.splitlines(keepends=True)
        n = before[name]["lines"]
        require(0<n<=len(chunks)==after[name]["lines"] and
                sha(b"".join(chunks[:n]))==before[name]["sha256"] and
                sha(raw)==after[name]["sha256"], "phase seal mismatch: "+name)
        trace[name] = ([json.loads(line) for line in chunks[:n]],
                       [json.loads(line) for line in chunks[n:]])
    return trace


def challenge(path, fixture):
    trials = inspect_responses(path, fixture)
    warm = read(path/"challenge"/"-1.body")
    require(warm["usage"]["prompt_tokens"]==len(fixture["warm"])==32768
            and warm["usage"]["completion_tokens"]==1 and len(warm["choices"])==1
            and warm["choices"][0]["finish_reason"] in ("length","stop"), "warm response")
    for row in trials:
        require(row["ids"] and all(type(i) is int and i>=0 for i in row["ids"])
                and 0<len(row["ids"])<=1024 and (row["finish"]=="stop" or
                (row["finish"]=="length" and len(row["ids"])==1024)), "stress output")
    return [dict(response_id=warm["id"],index=-1)]+trials


def first_difference(x,y):
    if x==y:
        return None
    return next((i for i,(l,r) in enumerate(zip(x,y),1) if l!=r), min(len(x),len(y))+1)


def match_ids(rows, records, stress=False):
    """Only allow this release's chat and raw completion ID suffixes."""
    remaining = {row["response_id"]:row for row in rows}
    require(len(remaining)==len(rows)==len(records), "HTTP/scheduler cardinality")
    result = []
    for r in records:
        rid = r["request_id"]
        key = re.sub(r"-[a-fA-F0-9]{8}$","",rid)
        if stress:
            require(key.endswith("-0"), "completion ID")
            key = key[:-2]
        elif rid in remaining:
            key = rid
        require(key in remaining, "unmatched or repeated scheduler request")
        result.append((r,remaining.pop(key)))
    return result


class Replay:
    """Replay admitted generations. Slots may be in flight, so avoid guessing LRU readiness."""

    def __init__(self):
        self.live = {}
        self.readback = set()
        self.seen = {}
        self.step = -1
        self.epoch = 0
        self.evictions = 0

    def phase(self, pairs):
        expected = []
        for step, group in groupby(pairs,key=lambda item:item[0]["step"]):
            require(step>self.step, "non-monotone scheduler step")
            self.step = step
            hot, cold = {}, {}
            for r,row in group:
                mode = r["mode"]
                slot,epoch = r["slot"], r["epoch"]
                n, digest = r["prefix_tokens"], r["prefix_sha"]
                count, offset = r["num_scheduled_tokens"], r["num_computed_tokens"]
                length = row["prompt_tokens"]
                ticket = sha(r["request_id"].encode())
                require(mode in MODES and type(count) is int and 0<count<=length
                        and offset==(n if mode=="hot" else 0), "invalid start or count")
                row.update(mode=mode,reused=n if mode=="hot" else 0)
                if mode=="native":
                    require(slot is epoch is digest is None and n==0, "native with prefix")
                    continue
                require(type(slot) is int and slot in (0,1) and type(epoch) is int and epoch>0
                        and type(n) is int and 1024<=n<=min(16384,length-2) and n%128==0 and
                        re.fullmatch("[0-9a-f]{64}",digest), "invalid geometry")
                if "prompt" in row:
                    require(digest==sha(struct.pack(f"<{n}I",*row["prompt"][:n])), "stress prefix")
                else:
                    require(self.seen.setdefault((row["sample_id"],n),digest)==digest,
                            "same natural prompt at a different digest")
                key = (slot,epoch,digest,n)
                require(slot not in cold, "slot selected twice during publication")
                if mode=="hot":
                    require(self.live.get(slot)==key and 2<=count<=length-n, "stale or invalid hit")
                    hot.setdefault(key,[]).append(ticket)
                else:
                    require(count==n and epoch>self.epoch and
                            all(k[0]!=slot for k in hot), "invalid publication")
                    self.epoch = epoch
                    cold[slot] = (key,ticket)
            # The worker restores before forward and publishes only afterwards.
            for key, ids in hot.items():
                if key not in self.readback:
                    expected.append(("readback",key,ids[0]))
                    self.readback.add(key)
                expected.append(("restore",key,ids))
            for slot,(key,ticket) in cold.items():
                self.evictions += int(slot in self.live)
                self.live[slot] = key
                expected.append(("publish",key,ticket))
        return expected


def check_events(expected, actual, rank):
    require(len(expected)==len(actual), "worker event count")
    result = dict(publish=0,readback=0,restored=0,bytes_published=0)
    for (kind,key,ids),row in zip(expected,actual):
        require(row["event"]==kind and row["rank"]==rank and
                (row["slot"],row["epoch"],row["prefix"],row["tokens"])==key,
                "worker generation or event order")
        if kind=="restore":
            require(row["requests"]==ids and row["kv_writer"]=="reshape_and_cache" and
                    (row["kv"],row["recurrent"],row["conv"])==(16,48,48), "restore coverage")
            result["restored"] += len(ids)
        else:
            require(row["request"]==ids, "wrong publication or readback ID")
            result[kind] += 1
            if kind=="readback":
                require(row["checked"]==128, "first restore not read back")
            else:
                require(0<row["nbytes"]<=512*1024**2, "invalid state bytes")
                result["bytes_published"] += row["nbytes"]
    return result


def workers(base,logs,code,live,plans):
    ranks = []
    for rank in range(4):
        natural, challenge_events = logs[f"worker-{rank}.jsonl"]
        init = natural[0]
        require(init["event"]=="init" and init["rank"]==rank and init["world_size"]==4 and
                init["graph"]=="FULL_DECODE_ONLY" and init["code"]==code, "worker initialization")
        require(not any((base/"tickets"/str(rank)).iterdir()), "orphan tickets")
        for slot,key in live.items():
            ready = base/f"slot-{slot}-rank-{rank}.ready"
            require(not ready.is_symlink() and ready.read_text().strip()==str(key[1]), "stale final slot")
        ranks.append(dict(rank=rank,physical=init["physical"],pid=init["pid"],
                          natural=check_events(plans[0],natural[1:],rank),
                          challenge=check_events(plans[1],challenge_events,rank)))
    require({r["physical"] for r in ranks}=={2,3,4,5} and len({r["pid"] for r in ranks})==4 and
            all(r[phase]==ranks[0][phase] for r in ranks for phase in ("natural","challenge")),
            "rank disagreement")
    return ranks


def coverage(rows):
    counts = Counter(r["mode"] for r in rows)
    return dict(n=len(rows),**{mode:counts[mode] for mode in MODES},
                prompt_tokens=sum(r["prompt_tokens"] for r in rows),
                reused_tokens=sum(r["reused"] for r in rows))


def outcomes(pairs):
    n = len(pairs)
    arms = {}
    for i,arm in enumerate(("A","B")):
        rows = [p[i] for p in pairs]
        truncated = [r for r in rows if not r["natural_stop"]]
        arms[arm] = dict(correct=sum(r["correct"] for r in rows),truncated=len(truncated),
                         truncated_correct=sum(r["correct"] for r in truncated),
                         unparsed=sum(not r["prediction"] for r in rows),
                         completion_tokens=sum(r["completion_tokens"] for r in rows))
    delta = arms["A"]["correct"] - arms["B"]["correct"]
    return dict(n=n,**arms,loss_pp=100*delta/n if n else None,
                relative_loss_pct=100*delta/arms["A"]["correct"] if arms["A"]["correct"] else None,
                option_changes=sum(a["prediction"]!=b["prediction"] for a,b in pairs),
                finish_changes=sum(a["natural_stop"]!=b["natural_stop"] for a,b in pairs))


def verify(a,b,wheel,active):
    l,none = service(a,"A")
    r,installed = service(b,"B")
    require(r["cmd"].pop()=="--enable-hypic" and "--enable-hypic" not in l["cmd"], "flag")
    launchers = (l.pop("launcher"), r.pop("launcher"))
    require(l==r and none is None and not (a/"prefix").exists() and installed==sha(wheel.read_bytes())
            and l["inputs"]==sha(active.read_bytes())==ACTIVE_SHA, "changed protocol or package")
    with ZipFile(wheel) as z:
        code = sha(z.read("hypic_prefix/boundary.py"))
        metadata, = [name for name in z.namelist() if name.endswith(".dist-info/METADATA")]
        require(b"Version: 0.2.0.dev1" in z.read(metadata).splitlines(), "wheel version")

    report = score(a/"quality",b/"quality")
    candidate, = report["candidates"]
    cfg = read(b/"quality"/"config.json")
    require(l["client"]==cfg["client_sha256"] and l["data"]==report["data_sha256"]
            and l["ensemble"]==report["ensemble_sha256"] and cfg["concurrency"]==16
            and candidate["observed_prompt_tokens"]==candidate["expected_prompt_tokens"]==2967281
            and candidate["scores"]["all"]["n_per_round"]==127, "wrong natural evaluation")
    fixture = read(active)
    left,right = [challenge(d,fixture) for d in (a,b)]
    logs = sealed(b)
    ordinary,stress = logs["scheduler.jsonl"]
    natural, paired = [], []
    for phase in phases(3):
        x,y = [sorted(lines(d/"quality"/phase/"details.jsonl"),key=lambda row:row["index"]) for d in (a,b)]
        for u,v in zip(x,y):
            require(u["sample_id"]==v["sample_id"] and u["request_sha256"]==v["request_sha256"], "QA pairing")
            v["phase"] = phase
            natural.append(v)
            if phase!="smoke":
                paired.append((u,v))
    require(len(natural)==383 and len(paired)==381, "incomplete natural phases")
    for row,item in zip(right,[dict(prompt=fixture["warm"])]+fixture["rows"]):
        row.update(prompt_tokens=32768,prompt=item["prompt"])
    require(len({x["response_id"] for x in natural+right})==392, "duplicate response")
    natural_pairs = match_ids(natural,ordinary)
    stress_pairs = match_ids(right,stress,True)
    require(stress_pairs[0][1]["index"]==-1 and stress[1]["step"]>stress[0]["step"],
            "missing separate challenge warmup")
    replay = Replay()
    plans = (replay.phase(natural_pairs),replay.phase(stress_pairs))
    ranks = workers(b/"prefix",logs,code,replay.live,plans)
    measured = [v for u,v in paired]
    by_mode = {mode:outcomes([(x,y) for x,y in paired if y["mode"]==mode]) for mode in MODES}
    by_phase = {name:coverage([v for v in natural if v["phase"]==name]) for name in phases(3)}
    trials = []
    for x,y in zip(left[1:],right[1:]):
        require(x["request_sha256"]==y["request_sha256"], "unmatched challenge")
        trials.append(dict(index=x["index"],A=x["correct"],B=y["correct"],mode=y["mode"],reused=y["reused"],
                           same_option=x["prediction"]==y["prediction"],same_text=x["text_sha256"]==y["text_sha256"],
                           same_ids=x["ids"]==y["ids"],first_difference=first_difference(x["ids"],y["ids"]),
                           finish=[x["finish"],y["finish"]],tokens=[x["completion_tokens"],y["completion_tokens"]]))
    return dict(verified_receipts=True,wheel=installed,launchers=launchers,ranks=ranks,
                eviction_count=replay.evictions,historical_verified=False,proxy=candidate["scores"],
                natural=dict(all_including_smoke=coverage(natural),measured=coverage(measured),by_phase=by_phase,
                             paired=outcomes(paired),by_mode=by_mode),challenge=dict(warmup=coverage(right[:1]),
                             measured=coverage(right[1:]),trials=trials))


if __name__=="__main__":
    print(json.dumps(verify(*map(Path,sys.argv[1:])),allow_nan=False))

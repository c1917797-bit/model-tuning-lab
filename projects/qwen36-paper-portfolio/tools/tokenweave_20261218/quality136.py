"""S136. Long-background C32 diagnostic on the S53 stack. No full score credit."""
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
import sys
import smoke57 as s

SOURCE = "50a6c565d44feb776ce3123bc3f62a66cfd56d957b4809ba647732edf77e38fe"
ORDINALS = (0, 1, 1319, 1320, 1483, 1484)


def longest(rows):
    # Non-overlapping blocks after the two frozen MMLU cases. Only lengths
    # are used, before inference. No filtering by labels or predictions.
    s.need(len(rows) == 15525 and all(i == x["ordinal"] and x["task"] == "MMLU"
           for i, x in enumerate(rows[1483:], 1483)), "catalog order")
    size, start = max((sum(x["prompt_tokens"] for x in rows[i:i+26]), i)
                      for i in range(1485, len(rows)-25, 26))
    s.need((start, size) == (4787, 75181), "background drift")
    return rows[start:start+26]


def setup(d):
    s.pin(Path(s.__file__).resolve(), SOURCE)
    t = s.setup(d)
    scored = [(i, b) for i, b in t.batch[0] if i["score_frozen_smoke"]]
    s.need(tuple(i["ordinal"] for i, _ in scored) == ORDINALS, "score cases")
    n = t.f.native
    ready, w, catalog, _ = n.frozen()
    rows = [r for spec in w.planned_shards(catalog, "full")
            for r in w.catalog_shard(catalog, "full", spec)]
    extra = []
    with ExitStack() as stack:
        sources = n.opens(w, catalog, stack)
        for r in longest(rows):
            body = w.request_body(catalog, r, ready["alias"], sources)
            item = dict(task=r["task"], ordinal=r["ordinal"], id=r["id"],
                        prompt_sha256=r["prompt_token_ids_sha256"], prompt_tokens=r["prompt_tokens"],
                        request_body_sha256=w.C.digest(body), score_frozen_smoke=False)
            extra.append((item, body))
    batch = extra[:13] + scored + extra[13:]
    for i, b in batch:
        s.check_body(i, b)
        s.need(w.C.digest(b) == i["request_body_sha256"], "body")
    s.need(len({i["id"] for i, _ in batch}) == 32, "duplicate")
    t.batch = [batch]
    t.wave = w.C.digest([i for i, _ in batch])
    s.need(t.wave != s.FROZEN, "wrong binding")
    return t


@contextmanager
def wave(t):
    # One arm per interpreter. Bind the new request index only while using
    # the S57 entry writer and reader, never during the original checks.
    old = s.FROZEN
    try:
        s.FROZEN = t.wave
        yield
    finally:
        s.FROZEN = old


def main():
    action, base = sys.argv[1:3]
    t = setup(Path(base).resolve(strict=True))
    with wave(t):
        if action == "run":
            s.run(t, sys.argv[3])
            return
        if action == "plan":
            a = s.make(t, "A", Path("/plan/native"), 1)[0]
            b = s.make(t, "B", Path("/plan/candidate"), 1)[0]
            s.need(a["argv"] == b["argv"] and a["base_env_sha"] == b["base_env_sha"]
                   and not a["plugin_hashes"] and b["plugin_hashes"], "comparison")
            out = dict(plugins=b["plugin_hashes"], perf=s.MEASURE, base_env=a["base_env_sha"],
                       prompts=sum(i["prompt_tokens"] for i, _ in t.batch[0]), rows=32)
        else:
            s.need(action == "audit", "command")
            arm = sys.argv[3]
            _, stats, _ = s.reopen(t, arm, Path(sys.argv[4]))
            out = dict(arm=arm, output=stats["output_tokens"], count=stats["requests"],
                       inflight=stats["peak_client_inflight"])
        print(json.dumps(dict(out, wave=t.wave, score_cases=6, formal=False), sort_keys=True))


if __name__ == "__main__":
    main()

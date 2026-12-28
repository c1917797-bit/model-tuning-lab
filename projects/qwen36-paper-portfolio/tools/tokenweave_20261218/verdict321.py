"""Reopen S307 in its original Q32 environment. Never grade text or emit answers."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from itertools import zip_longest
import json
from pathlib import Path
import sys
from unittest.mock import patch


JOB = "tw307-remaining.Kkn8k53Y"
LAUNCH = "b4df7daf14293ac93c9a9d5eddcf17cae10088e272cc6c532cc5256a3cf6a4f5"
RECEIPT = "c621d37e1b2222e1cb01ed08331177bc3baa7266cdfbd0b888f54805e210fcd6"
REFERENCE = "9618f4fcaf6b5905cdc15a7a49967af43363f5427c2c6ba0b40750d2e141e4e0"
WHEEL = "a6c125d79d6c70c00146b397b1937af72e9687a80bec8bd614dc503579e62c7b"
TARGETS = (15468, 15478)


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def verdict(score, wire, canonical):
    """Validate the original grade's output binding. Preserve nullable last-line status."""
    ids, text, finish = wire
    need(type(ids) is list and ids and all(type(t) is int and t >= 0 for t in ids)
         and type(text) is str and finish in ("stop", "length"), "invalid response")
    need(type(score["length"]) is int and score["length"] == len(ids)
         and score["finish"] == finish and score["ids"] == sha256(canonical(ids)).hexdigest()
         and score["text"] == sha256(text.encode()).hexdigest(), "response binding")
    need(type(score["correct"]) is bool and type(score["missing"]) is bool
         and not (score["correct"] and score["missing"])
         and (score["last"] is None or type(score["last"]) is bool), "invalid verdict")
    return {k: score[k] for k in ("correct", "missing", "last", "length", "finish")}


def join(a, b, packets, canonical, targets):
    """A and B are full ordered score lists, not partial lists of failed requests.

    packets yields (ordinal, native HTTP tuple, candidate HTTP tuple). The same
    targets can be checked against a future run even when all of them recover.
    """
    out, changed, lost = {}, [], []
    seen = set()
    for left, right, (ordinal, x, y) in zip(a, b, packets, strict=True):
        need(type(ordinal) is int and ordinal == left["ordinal"] == right["ordinal"]
             and ordinal not in seen, "ordinal binding")
        seen.add(ordinal)
        av, bv = verdict(left, x, canonical), verdict(right, y, canonical)
        pos = next((p for p, (s, t) in enumerate(zip_longest(x[0], y[0]), 1) if s != t), None)
        if pos is None:
            need(x == y and av == bv, "different text, finish or verdict for equal IDs")
        else:
            changed.append(ordinal)
        if av["correct"] and not bv["correct"]:
            lost.append(ordinal)
        if ordinal in targets:
            out[ordinal] = dict(ordinal=ordinal, A=av, B=bv, first_difference_one_based=pos)
    need(len(out) == len(targets) > 0, "missing or repeated target")
    return dict(records=[out[j] for j in targets], count=len(seen), changed=changed, lost=lost)


def packets(src, data, native, candidate):
    """Use the frozen parser and HTTP metadata on both complete shards, excluding retirement."""
    roots = native, candidate
    a, b = [src.q.read(root/"completed.json")["shard"] for root in roots]
    for (name, group, body), p, q in zip(src.batch.groups(data), a["packets"], b["packets"], strict=True):
        answers = []
        for root, done, expected in zip(roots, (a, b), (p, q), strict=True):
            rid = f"tw170-{done['nonce']}-{name}"
            meta, _, rows = src.batch.read_http(root/name, body, rid)
            need(meta == expected, "HTTP receipt")
            answers.append(rows)
        for (row, _, _), x, y in zip(group, *answers, strict=True):
            yield row["ordinal"], x, y


def replay(src, run, receipt, pin, part, origin, targets):
    """run must invoke the candidate's sealed audit, which revalidates the native pair."""
    src.q.pin(receipt, pin)
    raw = receipt.read_bytes()
    need(sha256(raw).hexdigest() == pin, "receipt digest")
    ref = json.loads(raw)
    src.q.pin(part/"results.sha256", ref["reference"])
    captures = []
    original = src.s.audit173.audit

    def capture(t, data, k, owner, key):
        score = original(t, data, k, owner, key)
        a = src.q.read(part/"A.score.json")
        need(a["arm"] == "A" and score["arm"] == "B" and
             k == a["profile"] == score["profile"] == ref["profile"] and
             data[-1] == a["index"] == score["index"] == ref["index"] and
             key == ref["launch"] and owner.name == score["owner"] == ref["owner"],
             "service binding")
        native = origin/a["owner"]/"native"
        result = join(a["scored"], score["scored"], packets(src, data, native, owner/"candidate"),
                      data[2].C.canonical, targets)
        baseline = ref["versus_AB"][0]
        need(baseline["arm"] == "A" and result["changed"] == baseline["different"]
             and result["lost"] == baseline["frozen_lost"] and result["count"] == ref["count"],
             "full shard mismatch")
        captures.append(result)
        return score

    with patch.object(src.s.audit173, "audit", capture), redirect_stdout(StringIO()) as buf:
        run()
    need(buf.getvalue().encode() == raw and len(captures) == 1, "audit reproduction")
    result = captures[0]
    return dict(profile=ref["profile"], index=ref["index"], wheel=ref["wheel"],
                receipt=pin, reference=ref["reference"], count=result["count"],
                changed=len(result["changed"]), frozen_lost=len(result["lost"]),
                records=result["records"], formal=False, lossless=False)


def check(l):
    job = l/JOB
    need(sha256((job/"launch.sha256").read_bytes()).hexdigest() == LAUNCH, "S307 launch")
    sys.path.insert(0, str(job))
    import remaining307 as src
    need(Path(src.__file__).resolve() == (job/"remaining307.py").resolve(), "audit source")
    src.q.checked(job, LAUNCH)
    part = l/"tw195-resume.4gXHL2fW/32/part-122"
    result = replay(src, lambda: src.main("audit", LAUNCH, 122), job/"result122.json",
                    RECEIPT, part, l, TARGETS)
    need((result["profile"], result["index"], result["count"]) == (32, 122, 90)
         and result["wheel"] == WHEEL and result["reference"] == REFERENCE and
         result["frozen_lost"] == len(TARGETS) and all(
             r["A"]["correct"] and not r["B"]["correct"] for r in result["records"]),
         "S307 loss set")
    return result


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), sort_keys=True, allow_nan=False))

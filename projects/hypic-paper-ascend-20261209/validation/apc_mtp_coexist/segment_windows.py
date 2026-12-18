"""Exact token-window opportunity for segment caching on already audited native requests."""
from array import array
from hashlib import sha256
import json
from pathlib import Path
import sys


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def distinct(rows, width):
    """Class a 2w-window by the pair of exact w-window classes, collision free."""
    classes = {}
    doubled = []
    for row in rows:
        result = array("I")
        for i in range(len(row)-width):
            key = (row[i]<<32) | row[i+width]
            result.append(classes.setdefault(key, len(classes)))
        doubled.append(result)
    return doubled


def coverage(classes, width, n_warm=2):
    # All occurrences in a single request have the same owner.
    first = {}
    for owner,row in enumerate(classes):
        for c in row:
            if first.setdefault(c,owner) != owner:
                first[c] = -1
    warm = set().union(*classes[:n_warm])
    warm_rows = peer_rows = warmed = repeated = 0
    for row in classes[n_warm:]:
        right = limit = 0
        for i,c in enumerate(row):
            if first[c] == -1:
                peer_rows += min(width,i+width-right)
                right = i+width
            if c in warm:
                warm_rows += min(width,i+width-limit)
                limit = i+width
        warmed += int(limit>0)
        repeated += int(right>0)
    return dict(warm_rows=warm_rows, any_other_rows=peer_rows,
                warm_requests=warmed, any_other_requests=repeated)


def scan(rows, begin, maximum=4096):
    length = len(rows[0])
    require(all(len(r)==length and all(0<=t<2**32 for t in r) for r in rows), "invalid tokens")
    classes = [array("I",r[begin:]) for r in rows]
    width, report = 1, {}
    while width * 2 <= min(maximum, length-begin):
        classes = distinct(classes,width)
        width *= 2
        if width >= 16:
            report[width] = coverage(classes,width)
            if not report[width]["any_other_rows"]:
                break
    return dict(begin=begin, rows=(length-begin)*(len(rows)-2), coverage=report)


def read_arm(arm, length):
    plan = json.loads((arm/"ENTRY_PLAN.json").read_bytes())
    frozen = {32768:"d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99",
              65536:"ac61bd44c17e9420c642ed16891edf8714b2184bc4db9a623c48cbf79b0e9ea6"}
    require(plan["arm"]=="A" and plan["pins"]["prompts"]==frozen[length], "unrecognized A")
    keys = [f"warmup-{i:02}" for i in range(2)] + [f"request-{i:02}" for i in range(32)]
    prefix = 16384 if length==32768 else 19
    rows, requests = [], []
    for i,k in enumerate(keys):
        d = arm/"client"/k
        body = (d/"request.json").read_bytes()
        r = json.loads((d/"receipt.json").read_bytes())
        uid = sha256(body).hexdigest()
        require(uid==r["request_sha256"] and r["key"]==k and r["http_status"]==200
                and len(r["output_token_ids"])==512 and not r["error"], "request or length")
        usage, = r["usage"]
        hits = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        if i >= 2:
            require(hits==(16128 if length==32768 else 0), "APC drift")
        row = json.loads(body)["prompt"]
        require(len(row)==length and (not rows or row[:prefix]==rows[0][:prefix]), "prefix")
        rows.append(row)
        requests.append(uid)
    # Remove the common prefix from BOTH query and donor. Measure the remaining
    # workload, even granting an oracle that can reuse all concurrent peers.
    return dict(prompts=frozen[length], requests_sha=sha256("".join(requests).encode()).hexdigest(),
                nonprefix=scan(rows,prefix), measured_apc=16128 if length==32768 else 0)


if __name__=="__main__":
    if len(sys.argv)!=3:
        raise SystemExit("pass the Q32 and Q64 native arm directories")
    print(json.dumps({n:read_arm(Path(p),n) for n,p in zip([32768,65536],sys.argv[1:])}))

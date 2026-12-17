"""Exact cross-request overlap audit on the frozen Qwen3.8 token input."""
from array import array
from hashlib import sha256
import json
from pathlib import Path
import sys


def count_reusing_requests(rows, prefix=16384, width=64):
    seen = set()
    hits = 0
    for row in rows:
        data = array("I", row[prefix:]).tobytes()
        step = array("I").itemsize
        n = width * step
        windows = {data[j:j+n] for j in range(0, len(data) - n + 1, step)}
        hits += not seen.isdisjoint(windows)
        seen.update(windows)
    return hits


if __name__ == "__main__":
    raw = Path(sys.argv[1]).read_bytes()
    if sha256(raw).hexdigest() != "d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99":
        raise ValueError("unexpected frozen token file")
    f = json.loads(raw)
    rows = f["warmup"] + f["requests"]
    if len(f["warmup"]) != 2 or len(f["requests"]) != 32 or any(len(r) != 32768 for r in rows):
        raise ValueError("unexpected geometry")
    prefix = next(i for i, col in enumerate(zip(*rows)) if len(set(col)) > 1)
    if f["prefix_tokens"] != 16384 or prefix < f["prefix_tokens"]:
        raise ValueError("unexpected prefix")
    print(json.dumps(dict(common_prefix=prefix, cross_suffix_64_token_hits=count_reusing_requests(rows),
                          rows=len(rows), excluded_prefix=f["prefix_tokens"],
                          cross_suffix_512_hits_after_16128=count_reusing_requests(rows, 16128, 512))))

"""Count possible HYPIC matches on yyp without saving any prompt or tensor.

Queries include only timed requests. Sources are all other rows, at any
position including APC hits, both warmups and even later arrivals. A match
can straddle the APC boundary. This relaxes all scheduling, authorization,
alignment, seam and layer-state constraints and therefore only bounds work.
"""
from array import array
import json
from pathlib import Path
import sys

from audit_hypic_34 import INPUT, KEYS, freeze, require


def opportunities(rows, *, warmups, apc, shared, width):
    n = len(rows[0])
    require(0 <= warmups < len(rows) and 0 <= apc <= shared <= n and 1 <= width <= n,
            "geometry")
    require(all(len(row) == n and row[:shared] == rows[0][:shared] for row in rows), "common prefix")
    step = array("I").itemsize
    encoded = [array("I", row).tobytes() for row in rows]
    flags = [[bytearray(n), bytearray(n)] for _ in rows]
    for order in (range(len(rows)), reversed(range(len(rows)))):
        seen = {}
        for i in order:
            row = encoded[i]
            if i >= warmups:
                any_pos, shifted = flags[i]
                for pos in range(max(0, apc-width+1), n-width+1):
                    match = seen.get(row[pos*step:(pos+width)*step])
                    if match is None:
                        continue
                    start = max(apc, pos)
                    span = b"\x01" * (pos+width-start)
                    any_pos[start:pos+width] = span
                    if match != pos:
                        shifted[start:pos+width] = span
            # Query before inserting this complete row, to exclude self matches.
            # -1 means that this key already occurs at two different offsets.
            for pos in range(n-width+1):
                key = row[pos*step:(pos+width)*step]
                if seen.setdefault(key, pos) != pos:
                    seen[key] = -1

    def summary(column):
        marks = [pair[column] for pair in flags[warmups:]]
        counts = [sum(mask) for mask in marks]
        return dict(requests_with_match=sum(c > 0 for c in counts), rows=sum(counts),
                    beyond_shared_prefix=sum(sum(mask[shared:]) for mask in marks),
                    max_union_in_one_request=max(counts))
    total = (len(rows)-warmups)*(n-apc)
    return dict(width=width, timed_rows_after_apc=total, any_offset=summary(0), different_offset=summary(1))


def main(path):
    prompts = freeze(path)
    rows = [prompts[k] for k in KEYS]
    common = next(i for i, col in enumerate(zip(*rows)) if len(set(col)) > 1)
    require(common == 16390, "unexpected shared prefix")
    sizes = [opportunities(rows, warmups=2, apc=16128, shared=common, width=w) for w in (9, 64)]
    print(json.dumps(dict(input_sha256=INPUT, shared_prefix=common, apc=16128, results=sizes), indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""Bind private ADD timestamps to S226 send/queue clocks. Never use payloads."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import hops226 as h


ROW = struct.Struct("<16sII12Q")
LIMIT = 512
FIELDS = ("poll", "receive", "decode")


def decode(buf):
    h.check(len(buf) == ROW.size*LIMIT, "trace length")
    events = []
    for row in ROW.iter_unpack(buf):
        if not row[1]:
            break
        tag, pid, tid, *stamps = row
        h.check(tid > 0 and min(stamps) > 0, "identity")
        for i in (0, 4, 8):
            h.check(stamps[i] <= stamps[i+1] and stamps[i+2] <= stamps[i+3], "interval")
            if i:
                h.check(stamps[i-3] <= stamps[i] and stamps[i-1] <= stamps[i+2], "order")
        if events:
            prev = events[-1]
            h.check(prev[1:3] == row[1:3] and prev[12] <= row[3] and prev[14] <= row[5], "writer")
        events.append(row)
    h.check(events and not any(buf[len(events)*ROW.size:]) and
            len({x[0] for x in events}) == len(events), "occupied prefix")
    return events


def bind(socket, api, core):
    rows = []
    for s, a, c in zip(socket, api, core, strict=True):
        h.check(s[:3] == c[:3] and a[0] == s[0] and a[4] <= s[8] and
                s[12] <= c[3] and s[14] <= c[6], "endpoint")
        rows.append(dict(zip(FIELDS, [s[j:j+4] for j in (3, 7, 11)], strict=True)))
    return rows


def gap(rows, group):
    # From first to last preprocess entry. Idle time before ADD #1 is not part of this span.
    span = group[-1][3]-group[0][3]
    cpu = group[-1][6]-group[0][6]
    cost = {}
    for kind in FIELDS:
        parts = [r[kind] for r in rows[1:]]
        cost[kind] = [sum(x[1]-x[0] for x in parts), sum(x[3]-x[2] for x in parts)]
    cost["preprocess"] = [sum(c[5]-c[3] for c in group[:-1]), sum(c[7]-c[6] for c in group[:-1])]
    cost["other"] = [span-sum(x[0] for x in cost.values()), cpu-sum(x[1] for x in cost.values())]
    h.check(min(cost["other"]) >= 0, "span accounting")
    return dict(preprocess_span_ns=span, thread_cpu_ns=cpu, intervals_ns=cost)


def frontier(row, cut):
    for name in FIELDS:
        start, stop, _, _ = row[name]
        if cut < start:
            return "before_"+name
        if cut < stop:
            return "in_"+name
    return "after_decode"


def inspect(root, receipt):
    path = Path(root)/"socket.bin"
    h.check(path.is_file() and not path.is_symlink(), "private trace")
    buf = path.read_bytes()
    sock = decode(buf)
    api, core = [h.decode((root/name).read_bytes()) for name in ("submit.bin", "decoded.bin")]
    trace = list(map(json.loads, (root/"arrival.jsonl").read_bytes().splitlines()))
    rows = bind(sock, api, core)
    waves = h.summarize(api, core, trace, [32]*12)
    taken = [t["step"] for t in trace for _ in t["arrivals"]]
    end = {t["step"]:t["end"] for t in trace}
    h.check(len(rows) == 385 and len(waves) == len(receipt["segments"]["waves"]), "total")
    packets = []
    for j, (wave, ref) in enumerate(zip(waves, receipt["segments"]["waves"], strict=True)):
        start = 32*j
        stop = start+32
        h.check(dict(wave, first=ref["first"]) == ref, "matches arrival audit")
        detail = gap(rows[start:stop], core[start:stop])
        cut = end[taken[start]+1]
        late = [i for i in range(start, stop) if core[i][3] > cut]
        detail.update(first=ref["first"], late=len(late),
                      already_returned=sum(api[i][5] <= cut for i in late),
                      receiver_at_cut=frontier(rows[late[0]], cut) if late else None)
        packets.append(detail)
    total = {k:[sum(p["intervals_ns"][k][j] for p in packets) for j in (0, 1)]
             for k in packets[0]["intervals_ns"]}
    return dict(sha256=sha256(buf).hexdigest(), packets=packets, ns=total, tags=len(rows),
                late=sum(p["late"] for p in packets), measurement_only=True)

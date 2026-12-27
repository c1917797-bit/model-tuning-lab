"""Join FIFO counters with actual engine steps and sealed HTTP batch sizes."""


def need(ok, label):
    if not ok:
        raise ValueError(label)


def summarize(rows, sizes, frames):
    need(rows and len({r["pid"] for r in rows}) == 1, "single core")
    need(len(sizes) == len(frames) > 0 and min(sizes) >= 1, "packet sizes")
    records, events = {}, []
    last_end = last_put = last_get = 0
    prev = 0
    for row in rows:
        step = row["step"]
        need(prev < step and last_end <= row["begin"] <= row["end"], "clock")
        for put, get in row["arrivals"]:
            need(last_put <= put <= get and last_get <= get and row["begin"] <= get <= row["end"], "queue")
            events.append((step,put,get))
            last_put, last_get = put, get
        prev, last_end = step, row["end"]
        records[step] = row
    # run_busy_loop can exit before a final flush of the one-token retirement.
    n = sum(sizes)
    need(len(events) in (n, n+1), "ADD coverage")
    result = []
    pos = 0
    last_step = 0
    for size, frame in zip(sizes, frames, strict=True):
        wave = events[pos:pos+size]
        pos += size
        first = wave[0][0]
        need(first > last_step and first+1 in records, "serial packet")
        last_step = wave[-1][0]
        second = records[first+1]
        cut = second["end"]
        take1 = sum(s == first for s,_,_ in wave)
        take2 = sum(s <= first+1 for s,_,_ in wave)
        ready = sum(p <= cut for _,p,_ in wave)
        need(0 < take1 <= take2 <= ready <= size, "frontier")
        p = frame["prefill"]
        need(len(p) >= 2 and p[0][0] <= take1 and p[1][0] <= take2, "step binding")
        result.append(dict(first=frame["first"], size=size, first_intake=take1,
            cumulative_second=take2, visible_by_return=ready,
            late=size-ready, first_prefill=p[0][0], second_prefill=p[1][0],
            second_context=p[1][1], drain_to_poll_ns=second["begin"]-records[first]["end"],
            last_put_minus_return_ns=wave[-1][1]-cut,
            enqueue_span_ns=wave[-1][1]-wave[0][1],
            max_interarrival_ns=max((b[1]-a[1] for a,b in zip(wave,wave[1:])),default=0)))
    if len(events) > n:
        need(events[-1][0] > last_step, "retirement")
    return dict(packets=result, requests=n, retirement_seen=len(events)>n)

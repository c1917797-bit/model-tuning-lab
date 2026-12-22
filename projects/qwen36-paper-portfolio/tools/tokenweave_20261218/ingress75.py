"""S75. CPU-only paired loopback, original Q32 or Q64 BS32 HTTP threads.

Run once per length from D/tw19wd with tw19wd, wire41, ingress41 and
tw22paper on PYTHONPATH. A dedicated interpreter is required per length.
Only the calling sender thread and its newly created workers use affinity.
This does not reserve a CPU or grant timing, device or numerical admission.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from statistics import median
import threading

import wire41 as w
from wire41 import check

SOURCE = "6f366094ee4d3ac3784c32791d82f559a46baaaeaa16284f0ff89a5ae074926f"


def _get():
    return frozenset(os.sched_getaffinity(0))


def _set(mask):
    # Linux id 0 is the calling thread. Never set the receiver's affinity.
    os.sched_setaffinity(0, mask)


@contextmanager
def _sender(allowed, cpu, pin):
    check(_get() == allowed and len(allowed) > 1 and cpu in allowed, "sender CPU set drift")
    target = frozenset([cpu]) if pin else allowed
    try:
        if pin:
            _set(target)
        check(_get() == target, "sender placement failed")
        yield target
    finally:
        if pin:
            _set(allowed)
        check(_get() == allowed, "sender CPU set not restored")


def burst(c, allowed, cpu, pin):
    """Reuse the original receiver, HTTP 422 replies and per-body audit."""
    check(_get() == allowed, "affinity changed before receiver startup")

    def submit(ctx, port, out, candidate):
        # wire41.burst starts the separate listener and receives its port
        # before calling submit. The child has inherited the original mask.
        check(candidate is False and ctx is c and 0 < port < 65536, "sender contract")
        with _sender(allowed, cpu, pin) as expected:
            seen = {}
            lock = threading.Lock()

            def record():
                mask = _get()
                with lock:
                    seen[threading.get_ident()] = mask

            def executor(max_workers):
                check(max_workers == 32, "BS32 required")
                return w.ThreadPoolExecutor(max_workers=max_workers, initializer=record)

            # The initializer runs before request encoding and the original
            # 33-party barrier in both arms. Never route through the S42 pump.
            original = w.pump.bind(w.submit, ThreadPoolExecutor=executor)
            result = original(ctx, port, out, False)
            check(len(seen) == 32 and set(seen.values()) == {expected},
                  "sender worker placement")
            return result

    def audit(ctx, out, received, release, done, trace, port):
        check(trace is None and _get() == allowed, "transport or affinity drift")
        order = w.audit(ctx, out, received, release, done, trace, port)
        times = [r[2] for r in received[2:]]
        check(len(times) == 32 and times == sorted(times) and release <= times[0],
              "receiver chronology")
        return order, times[-1] - release

    one = w.pump.bind(w.burst, submit=submit, audit=audit)
    return one(c, False)


def summarize(rows):
    orders, times = zip(*rows)
    need = w.pump.dispersion(orders)
    check(all(type(t) is int and t > 0 for t in times), "missing receiver stamp")
    return dict(order=need, release_to_last_body_ns=list(times),
                median_last_body_ns=median(times), max_last_body_ns=max(times))


def run(c, runs=6, cpu=None):
    check(type(runs) is int and runs >= 6, "at least six pairs")
    check(c.length in (32768, 65536), "workload")
    allowed = _get()
    check(len(allowed) >= 2, "no distinct affinity control")
    if cpu is None:
        cpu = min(allowed)
    check(type(cpu) is int and cpu in allowed, "CPU outside original mask")
    samples = [[], []]
    for i in range(runs):
        for pin in ((False, True) if i % 2 == 0 else (True, False)):
            samples[pin].append(burst(c, allowed, cpu, pin))
            check(_get() == allowed, "affinity drift between runs")
    a, b = map(summarize, samples)
    return dict(input_tokens=c.length, runs_per_arm=runs, alternating=True,
                threads=32, barrier_parties=33, warmups_per_arm_run=2,
                original_mask_size=len(allowed), sender_cpu=cpu, cpu_exclusive=False,
                placement_verified=True, mask_restored=True,
                original=a, sender_affinity=b,
                mean_inversions_change=b["order"]["mean_inversions"]-a["order"]["mean_inversions"],
                median_last_body_change_ns=b["median_last_body_ns"]-a["median_last_body_ns"],
                order_pairs_independent=False, receiver="complete HTTP bodies on loopback",
                synthetic_http_422=runs*2*34, workload_body_match=True,
                model_run=False, worker_observed=False, throughput_claim=False,
                timing_authorized=False, numerical_gate_passed=False, formal=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("d", type=Path)
    cli.add_argument("length", type=int, choices=(32768,65536))
    cli.add_argument("--runs", type=int, default=6)
    cli.add_argument("--cpu", type=int)
    args = cli.parse_args()
    check(hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"),
          "Linux thread affinity required")
    check(w.digest(Path(w.__file__)) == SOURCE, "unexpected wire41")
    os.umask(0o077)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    ctx = w.prepare(args.d.resolve(strict=True), args.length)
    print(json.dumps(run(ctx,args.runs,args.cpu), sort_keys=True, allow_nan=False))

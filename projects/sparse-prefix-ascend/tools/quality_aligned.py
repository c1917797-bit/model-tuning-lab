"""Replay HYPIC dev3 native-boundary admission on QuALITY dev, offline.

Use the real plugin hooks with a serial first-prefill allocator. Assume an
eligible TP4 service, no APC/MTP, full idle-step budget and instant publication.
No vLLM engine, workers, model, timing or output correctness are simulated.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace as Obj
from unittest.mock import MagicMock, patch

from quality_auto import impl, path as scheduler_path
from quality_online import load, require


BUDGET = 40960
SEED = 20261218
SOURCE_SHA = sha256(scheduler_path.read_bytes()).hexdigest()


class SerialSession(impl._Session):
    def __init__(self):
        # All directory operations and ticket writes stay in memory.
        with patch.dict(os.environ, HYPIC_NATIVE_BOUNDARIES="1", HYPIC_TRACE="0"):
            super().__init__(MagicMock())
        require(self.aligned and impl.SLOTS == 2, "expected two native-boundary slots")

    def ready(self, item):
        return True

    def record(self, sched, output, selected):
        super().record(sched, output, selected)
        output.decision = selected.get(output.scheduled_new_reqs[0].req_id)


def first_prefill(sched, *, throttle_prefills):
    """Stand in for one idle vLLM admission, respecting both scheduler hooks."""
    req = sched._select_waiting_queue_for_scheduling().peek_request()
    start = req.num_computed_tokens
    config = sched.scheduler_config
    count = min(req.num_tokens - start, config.max_num_batched_tokens,
                sched.max_num_scheduled_tokens, config.long_prefill_token_threshold or BUDGET)
    count = sched._reserve_prefill_lookahead(req, start, count)
    require(count > 0, "unexpected deferred admission with a full serial budget")
    req.status = "RUNNING"
    row = Obj(req_id=req.request_id, num_computed_tokens=start, block_ids=())
    return Obj(scheduled_new_reqs=[row], num_scheduled_tokens={req.request_id: count})


def simulate(cases, threshold):
    require(threshold == 0 or threshold > 1, "invalid long-prefill threshold")
    width = min(BUDGET, threshold or BUDGET)
    session = SerialSession()
    config = Obj(max_num_batched_tokens=BUDGET, long_prefill_token_threshold=threshold)
    sched = Obj(max_num_scheduled_tokens=BUDGET, scheduler_config=config,
                _reserve_prefill_lookahead=lambda req, start, count: count)
    modes = Counter(native=0, cold=0, hot=0)
    native_reasons = Counter()
    reused = total = baseline_chunks = native_chunks = remaining_chunks = 0
    for i, (ids, _) in enumerate(cases, 1):
        total += len(ids)
        req = Obj(request_id=str(i), status="WAITING", prompt_token_ids=ids,
                  num_tokens=len(ids), num_prompt_tokens=len(ids), num_preemptions=0,
                  num_computed_tokens=0, num_output_placeholders=0, num_in_flight_tokens=0,
                  num_stale_output_tokens=0, spec_token_ids=[], mm_features=[], lora_request=None,
                  prompt_embeds=None, prompt_is_token_ids=None, pooling_params=None,
                  sampling_params=Obj(prompt_logprobs=None), cache_salt=None,
                  skip_reading_prefix_cache=False, kv_transfer_params=None,
                  ec_transfer_params=None, resumable=False, session_id=None,
                  abort_immediately=False, prefill_stats=None)
        require(impl._eligible(req), "expected an eligible plain text request")
        sched.current_step = i
        sched.requests = {req.request_id: req}
        sched._select_waiting_queue_for_scheduling = lambda: Obj(peek_request=lambda: req)
        out = impl._schedule(sched, first_prefill, session, "WAITING", False)
        # Ideal full-budget chunk counts, including the final partial chunk.
        # They do not predict how many engine steps or kernel calls were run.
        baseline_chunks += (len(ids) + BUDGET - 1) // BUDGET
        native_chunks += (len(ids) + width - 1) // width
        remaining_chunks += (len(ids) - req.num_computed_tokens + width - 1) // width
        item = out.decision
        if not item:
            if width > impl.MAX_PREFIX:
                reason = "width_above_max"
            elif width < impl.MIN_PREFIX or width % impl.ALIGN:
                reason = "unsupported_width"
            elif len(ids) < 2 * width:
                reason = "shorter_than_two_chunks"
            else:
                raise ValueError("unexplained serial fallback")
            native_reasons[reason] += 1
            modes["native"] += 1
            continue
        require(item["tokens"] == width == out.num_scheduled_tokens[req.request_id],
                "expected full native width")
        require(session.entries[item["slot"]]["epoch"] == item["epoch"],
                "decision not committed")
        modes[item["mode"]] += 1
        reused += req.num_computed_tokens
    require(reused == modes["hot"] * width, "restored prefix accounting mismatch")
    require(native_chunks - remaining_chunks == modes["hot"], "prefill accounting mismatch")
    return dict(threshold=threshold, width=width, n=sum(modes.values()), total=total,
                modes=modes, native_reasons=native_reasons, reused=reused,
                baseline_chunks=baseline_chunks, native_chunks=native_chunks,
                remaining_chunks=remaining_chunks,
                extra_native_chunks=native_chunks - baseline_chunks,
                extra_remaining_chunks=remaining_chunks - baseline_chunks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("--thresholds", nargs="+", type=int, default=[0, 16384, 8192, 2048, 2560])
    args = p.parse_args()
    cases = list(load(args.archive, args.tokenizer))
    require(len(cases) == 2086, "unexpected QuALITY dev count")
    shuffled = cases.copy()
    random.Random(SEED).shuffle(shuffled)
    result = {name: [simulate(rows, t) for t in args.thresholds]
              for name, rows in (("source", cases), ("shuffled", shuffled))}
    require(sha256(scheduler_path.read_bytes()).hexdigest() == SOURCE_SHA, "scheduler changed")
    print(json.dumps(dict(offline_serial=True, instant_publication=True, seed=SEED,
                          scheduler_sha256=SOURCE_SHA, budget=BUDGET, slots=impl.SLOTS,
                          **result), sort_keys=True))


if __name__ == "__main__":
    main()

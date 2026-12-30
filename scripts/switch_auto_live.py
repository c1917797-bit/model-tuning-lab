"""Bind live CPU decoding to the fixed-group collector, with no service claims."""

from contextlib import contextmanager

from switch_trial import digest, require
from switch_tuning import bound_sha


def veto(arm, width, index, group, limit, controls):
    """Negative evidence can stop a partial experiment. Positive selection still needs all rows."""
    location = dict(arm=arm, batch=width, ordinal=index)
    if any(r["empty"] or not r["stop"] or r["token_count"] >= limit for r in group["rows"]):
        return dict(location, action="review_truncation")
    key = width, index
    observation = digest(
        [
            [e["request_sha256"], e["input_ids_sha256"], r["answer_sha256"], r["token_count"]]
            for r, e in zip(group["rows"], group["events"])
        ]
    )
    if arm == "new_native":
        controls[key] = observation
    elif arm == "new_optimized" and key in controls and observation != controls[key]:
        return dict(location, action="answer_mismatch")
    return None


@contextmanager
def activate(runner, config, encoding, timeout_s):
    """Only the surrounding CPU model context can open or unload a checkpoint."""
    import torch

    import switch_rewrite_capture as capture

    original = torch.get_num_threads(), runner.optimized
    metadata = runner.model.metadata
    require(
        runner.backend == "native"
        and metadata["weights_sha256"] == config["weights_sha256"]
        and type(timeout_s) is int
        and timeout_s > 0,
        "changed CPU model, backend or deadline",
    )
    model = runner.model
    generate = runner.events
    expected = config.copy()

    def guard():
        require(
            runner.model is model
            and model.metadata["weights_sha256"] == expected["weights_sha256"]
            and runner.optimized is expected["optimized"]
            and torch.get_num_threads() == expected["threads"],
            "live CPU arm changed",
        )

    def collect(texts, keys, hashes, limit):
        guard()
        sample = capture._group(
            generate,
            tuple(texts),
            keys,
            hashes,
            dict(max_tokens=limit, temperature=0, seed=0, ignore_eos=False),
            timeout_s * 10**9,
            encoding=encoding,
            guard=guard,
        )
        guard()
        start = sample["start_ns"]
        rows, events = [], []
        for r in sample["requests"]:
            end = r["end_ns"] - start
            # The original CPU journal requires a positive first-step time.
            # Only a slot with actual tokens has an observable first token.
            first = r["first_ns"] - start if r["tokens"] else end
            rows.append(
                dict(
                    first_ns=first,
                    token_count=r["tokens"],
                    empty=r["empty"],
                    stop=r["finish"] in ("stop", "prefill"),
                    answer_sha256=r["answer_sha256"],
                )
            )
            events.append(
                dict(
                    request_sha256=r["request_sha256"],
                    input_ids_sha256=r["input_ids_sha256"],
                    last_ns=r["last_ns"] - start if r["tokens"] else None,
                    end_ns=end,
                )
            )
        return dict(wall_ns=max(e["end_ns"] for e in events), rows=rows, events=events)

    try:
        torch.set_num_threads(expected["threads"])
        runner.optimized = expected["optimized"]
        guard()
        yield collect
        guard()
    finally:
        runner.optimized = original[1]
        torch.set_num_threads(original[0])
        require((torch.get_num_threads(), runner.optimized) == original, "CPU arm not restored")


def check(group, keys=None, *, requests=None):
    """Recheck timing order, input identity and the exact slot order on replay."""
    events = group["events"]
    require(type(events) is list and len(events) == len(group["rows"]), "missing slot timing")
    for i, (row, e) in enumerate(zip(group["rows"], events)):
        require(
            type(e) is dict
            and e.keys() == {"request_sha256", "input_ids_sha256", "last_ns", "end_ns"}
            and bound_sha(e["request_sha256"])
            and bound_sha(e["input_ids_sha256"])
            and (keys is None or e["request_sha256"] == keys[i])
            and (
                requests is None
                or e["input_ids_sha256"] == requests[e["request_sha256"]]["input_ids_sha256"]
            )
            and type(e["end_ns"]) is int
            and row["first_ns"] <= e["end_ns"] <= group["wall_ns"],
            "changed live CPU request or completion",
        )
        last, first, count = e["last_ns"], row["first_ns"], row["token_count"]
        if count:
            require(
                type(last) is int
                and first <= last <= e["end_ns"]
                and (count != 1 or last == first)
                and row["answer_sha256"] != digest([]),
                "invalid last token",
            )
        else:
            require(
                last is None and first == e["end_ns"] and row["answer_sha256"] == digest([]),
                "missing or invented first token",
            )
    require(max(e["end_ns"] for e in events) == group["wall_ns"], "changed group wall time")

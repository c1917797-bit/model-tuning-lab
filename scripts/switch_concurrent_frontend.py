"""Tie both ends of a measured HTTP exchange to the actual in-process serving stack."""

from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import time

import switch_concurrent_client as client
import switch_concurrent_ranks as ranks
from switch_concurrent_observer import Observer
from switch_concurrent_source import checked, collect
from switch_trial import digest, require
from switch_tuning import bound_sha


def _live(handle, source, start):
    """No framework import. Use classes belonging to the caller's initialized app."""
    import switch_ascend_engine as adapter

    app, engine = handle.app, handle.engine_client
    handler = app.state.openai_serving_completion
    require(
        app.state.engine_client is engine and handler.engine_client is engine,
        "different frontend engine",
    )
    engine_py = Path(inspect.getfile(type(engine))).resolve(strict=True)
    root = engine_py.parents[2]
    require(
        engine_py == root / "v1/engine/async_llm.py"
        and Path(inspect.getfile(type(handler))).resolve(strict=True)
        == root / "entrypoints/openai/completion/serving.py"
        and collect(root) == checked(source),
        "changed frontend sources",
    )
    cfg = start["config"]
    expected = adapter.engine_args(
        handle.model_path, cfg, start["chunked_prefill"], start["arm"]["devices"]
    )
    adapter.observed(engine, expected)
    interval = engine.vllm_config.scheduler_config.stream_interval
    require(type(interval) is int and interval == 1, "buffered engine stream")
    return app, engine, handler


def _header(source, start):
    return dict(
        sample_sha256=start["sample_sha256"],
        activation_sha256=start["activation_sha256"],
        source_sha256=digest(checked(source)),
        stream_interval=1,
    )


class Tap:
    """The supervisor must call these methods outside the serving event loop."""

    def __init__(self, observer, record, model, cap):
        self.observer, self.record, self.model, self.cap = observer, record, model, cap

    def begin(self):
        self.observer.begin(len(self.record["segments"]))

    def seal(self, batch, rows, deadline):
        left = (deadline - time.perf_counter_ns()) / 1e9
        if left <= 0:
            raise TimeoutError
        segment = self.observer.drain(len(self.record["segments"]), timeout_s=min(left, 1))
        pins = [
            hashlib.sha256(client.request_body(self.model, text, self.cap)).hexdigest()
            for text in batch.values()
        ]
        record = dict(requests=pins, observed=segment)
        _match(rows, record, set(), {}, {})
        self.record["segments"].append(record)


@contextmanager
def observe(handle, source, start, *, max_tokens, patch_sha256, deadline_ns):
    """One switch, scoped to a single fresh service. Never edit installed files."""
    app, engine, handler = _live(handle, source, start)
    previous = app.middleware_stack
    require(
        callable(previous) and not isinstance(previous, Observer), "need an idle initialized app"
    )
    observer = Observer(previous, enabled=True, sample_sha256=start["sample_sha256"], engine=engine)
    record = dict(_header(source, start), segments=[], restored=False)
    record["before"] = ranks.read(handle, start, source, patch_sha256, deadline_ns)
    tap = Tap(observer, record, handle.model, max_tokens)
    app.middleware_stack = observer
    try:
        yield tap
        current = _live(handle, source, start)
        require(
            all(a is b for a, b in zip(current, (app, engine, handler)))
            and handle.model == tap.model,
            "different active service",
        )
        record["after"] = ranks.read(handle, start, source, patch_sha256, deadline_ns)
    finally:
        owned = app.middleware_stack is observer
        if owned:
            app.middleware_stack = previous
        original = observer.close()
        require(
            owned and original is previous and app.middleware_stack is previous,
            "serving middleware ownership lost",
        )
        record["restored"] = True


def _match(rows, segment, seen, by_prompt, by_request):
    """Join by actual SSE body digest. Completion order may differ from issue order."""
    require(
        type(segment) is dict
        and segment.keys() == {"requests", "observed"}
        and type(segment["requests"]) is list
        and type(segment["observed"]) is list
        and len(rows) == len(segment["requests"]) == len(segment["observed"]) > 0,
        "incomplete service observation",
    )
    observations = {}
    for event in segment["observed"]:
        require(
            type(event) is dict
            and event.keys() == {"request_body_sha256", "stream_sha256"}
            and all(map(bound_sha, event.values()))
            and event["stream_sha256"] not in observations,
            "invalid or repeated service response",
        )
        observations[event["stream_sha256"]] = event["request_body_sha256"]
    for row, pin in zip(rows, segment["requests"]):
        response = row["stream_sha256"]
        prompt = row["prompt_sha256"]
        require(
            bound_sha(pin)
            and response not in seen
            and observations.get(response) == pin
            and by_prompt.setdefault(prompt, pin) == pin
            and by_request.setdefault(pin, prompt) == prompt,
            "wrong serving process, request or response",
        )
        seen.add(response)


def verify(record, source, start, groups, seen, *, patch_sha256):
    require(
        type(record) is dict
        and type(record.get("segments")) is list
        and {"before", "after"} <= record.keys()
        and digest({k: v for k, v in record.items() if k not in ("segments", "before", "after")})
        == digest(dict(_header(source, start), restored=True))
        and len(record["segments"]) == len(groups),
        "unconfirmed service observation or release",
    )
    ranks.verify(record["before"], record["after"], start, source, patch_sha256, seen)
    by_prompt, by_request = {}, {}
    for rows, segment in zip(groups, record["segments"]):
        _match(rows, segment, seen, by_prompt, by_request)

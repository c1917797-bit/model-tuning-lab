"""Single-attempt loopback completions for an independently authorized, owned service.

The timestamps are observed SSE frame arrivals, never server-side token clocks.
The model-list pin detects alias drift, not checkpoint or hardware identity.
"""

import hashlib
import http.client
import json
import re
import socket
import threading
import time

import switch_probe as probe


LIMIT = 2 * 1024 * 1024


class UnsupportedStream(ValueError):
    """The service did not expose a distinct event for every token."""


def _check(ok):
    if not ok:
        raise ValueError("invalid concurrent completion")


def _unique(items):
    data = dict(items)
    _check(len(items) == len(data))
    return data


def _json(raw):
    obj = json.loads(
        raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=lambda _: _check(False)
    )
    _check(type(obj) is dict and "error" not in obj)
    return obj


def _pin(obj):
    return probe.digest(probe.encode(obj))


def _models(chunks, model):
    results = _json(b"".join(chunk for _, chunk in chunks))["data"]
    _check(type(results) is list)
    matches = [card for card in results if card["id"] == model]
    _check(len(matches) == 1)
    # Match the canary identity, excluding volatile timestamps and permission IDs.
    return _pin({k: matches[0].get(k) for k in ("id", "root", "parent", "max_model_len")})


def _frames(chunks, wire):
    pending = bytearray()
    data = []
    done = False
    for now, chunk in chunks:
        wire.update(chunk)
        lines = chunk.split(b"\n")
        pending.extend(lines[0])
        if len(lines) == 1:
            continue
        lines[0] = bytes(pending)
        pending = bytearray(lines.pop())
        for line in lines:
            line = line.removesuffix(b"\r")
            if line.startswith(b":"):
                continue
            if line:
                _check(not done and line.startswith(b"data:"))
                data.append(line[5:].lstrip(b" "))
            elif data:
                raw = b"\n".join(data)
                data.clear()
                if raw == b"[DONE]":
                    done = True
                else:
                    yield now, _json(raw)
    _check(done and not data and not pending)


def _ids(ids):
    _check(type(ids) is list and all(type(i) is int and 0 <= i < 2**31 for i in ids))
    return ids


def _stops(stop_ids):
    """Freeze the reviewed order for the HTTP body and the matching SSE response."""
    if stop_ids is None:
        return None
    _check(type(stop_ids) in (list, tuple))
    stops = tuple(stop_ids)
    _check(stops and all(type(i) is int and 0 <= i < 2**31 for i in stops))
    _check(len(set(stops)) == len(stops))
    return stops


def _stream(chunks, model, cap, *, stop_ids=None):
    stops = None if stop_ids is None else frozenset(_stops(stop_ids))
    wire = hashlib.sha256()
    prompt = first = last = identity = usage = cached = None
    output = []
    finished = False
    visible = False
    for now, event in _frames(chunks, wire):
        _check(usage is None and event["model"] == model)
        _check(event["object"] in ("text_completion", "text_completion.chunk"))
        tag = event["id"], event["object"]
        _check(type(tag[0]) is str and tag[0].strip() and identity in (None, tag))
        identity = tag
        choices = event["choices"]
        _check(type(choices) is list and len(choices) <= 1)
        choice = choices[0] if choices else {}
        for source in (event, choice):
            ids = source.get("prompt_token_ids")
            if ids is not None:
                _check(_ids(ids) and (prompt is None or ids == prompt))
                prompt = ids
        usage = event.get("usage")
        if choices:
            _check(not finished and type(choice["index"]) is int and choice["index"] == 0)
            _check(type(choice["text"]) is str and not choice.get("tool_calls"))
            visible |= bool(choice["text"].strip())
            finish = choice.get("finish_reason")
            _check(finish in (None, "stop"))
            finished = finish == "stop"
            ids = choice.get("token_ids")
            if ids is not None:
                _ids(ids)
            if ids:
                # Never invent inter-token intervals within a buffered response.
                if len(ids) != 1 or last is not None and now <= last:
                    raise UnsupportedStream
                _check(len(output) < cap)
                _check(stops is None or not output or output[-1] not in stops)
                output.extend(ids)
                first = now if first is None else first
                last = now
            else:
                if choice["text"]:
                    raise UnsupportedStream
                _check(not choice["text"] and (finished or (not output and prompt)))
            # A final metadata-only frame can follow the last token. The
            # emitted ID is authoritative even when stop_reason is absent.
            if finished and stops is not None:
                _check(output and output[-1] in stops)
            stop_id = choice.get("stop_reason")
            if stop_id is not None:
                _check(finished and output and type(stop_id) is int and stop_id == output[-1])
        else:
            _check(usage is not None)
        if usage is not None:
            if not prompt:
                raise UnsupportedStream
            _check(finished and output and prompt and type(usage) is dict)
            for name, count in (
                ("prompt_tokens", len(prompt)),
                ("completion_tokens", len(output)),
                ("total_tokens", len(prompt) + len(output)),
            ):
                _check(type(usage[name]) is int and usage[name] == count)
        details = usage.get("prompt_tokens_details") if usage is not None else None
        _check(details is None or type(details) is dict)
        for source in (event, choice, usage or {}, details or {}):
            for key in ("cached_tokens", "num_cached_tokens"):
                hits = source.get(key)
                if hits is not None:
                    _check(type(hits) is int and hits == 0)
                    cached = 0
    _check(usage is not None and visible)
    return dict(
        input_tokens=len(prompt),
        input_ids_sha256=_pin(prompt),
        tokens=len(output),
        answer_sha256=_pin(output),
        first_ns=first,
        last_ns=last,
        finish="stop",
        cached_tokens=cached,
        stream_sha256=wire.hexdigest(),
        **({"stop_id": output[-1]} if stops is not None else {}),
    )


def _exchange(address, model, deadline_ns, stop, body=None, cap=None, *, stop_ids=None):
    _check(type(address) is tuple and len(address) == 2)
    host, port = address
    _check(type(host) is str and host in ("127.0.0.1", "::1"))
    _check(type(port) is int and 1 <= port <= 65535)
    _check(type(model) is str and re.fullmatch(r"[a-zA-Z0-9_./:+-]{1,256}", model))
    _check(type(deadline_ns) is int and isinstance(stop, threading.Event))
    listing = body is None
    stop_ids = _stops(stop_ids)
    _check(not listing or stop_ids is None)
    mime = "application/json" if listing else "text/event-stream"
    closed = threading.Event()

    def clock():
        now = time.perf_counter_ns()
        if stop.is_set() or now >= deadline_ns:
            raise TimeoutError
        return now

    def chunks(response):
        left = probe.LIMIT if listing else LIMIT
        while True:
            clock()
            raw = response.read1(min(65536, left + 1))
            now = clock()
            if not raw:
                _check(response.length in (None, 0))
                return
            left -= len(raw)
            _check(left >= 0)
            yield now, raw

    # A socket timeout alone allows a slow trickle to exceed an absolute deadline.
    def interrupt(sock):
        while not closed.is_set():
            left = (deadline_ns - time.perf_counter_ns()) / 1e9
            if stop.is_set() or left <= 0:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                return
            closed.wait(min(0.02, left))

    conn = http.client.HTTPConnection(host, port, timeout=(deadline_ns - clock()) / 1e9)
    try:
        conn.connect()
        conn.auto_open = False
        guard = threading.Thread(target=interrupt, args=(conn.sock,), daemon=True)
        guard.start()
        try:
            clock()
            if listing:
                conn.request("GET", "/v1/models")
            else:
                conn.request(
                    "POST",
                    "/v1/completions",
                    body,
                    {"Content-Type": "application/json", "Accept": mime},
                )
            with conn.getresponse() as response:
                _check(response.status == 200 and response.headers.get_content_type() == mime)
                _check(response.headers.get("Content-Encoding", "identity") == "identity")
                data = chunks(response)
                result = (
                    _models(data, model)
                    if listing
                    else _stream(data, model, cap, stop_ids=stop_ids)
                )
                clock()
                return result
        finally:
            closed.set()
            guard.join()
    finally:
        conn.close()


def request_body(model, prompt, cap, *, stop_ids=None):
    stops = _stops(stop_ids)
    return probe.encode(
        dict(
            model=model,
            prompt=prompt,
            add_special_tokens=False,
            echo=False,
            temperature=0,
            seed=0,
            ignore_eos=False,
            n=1,
            max_tokens=cap,
            return_token_ids=True,
            stream=True,
            stream_options=dict(include_usage=True),
            **({"stop_token_ids": list(stops)} if stops is not None else {}),
        )
    )


def _call(address, model, deadline_ns, stop, generation=None, *, stop_ids=None):
    try:
        if generation is None:
            return _exchange(address, model, deadline_ns, stop, stop_ids=stop_ids)
        prompt, cap = generation
        _check(
            type(prompt) is str
            and 0 < len(prompt) <= LIMIT
            and len(prompt.encode("utf-8")) <= LIMIT
        )
        _check(type(cap) is int and 1 <= cap < 2**31)
        stop_ids = _stops(stop_ids)
        body = request_body(model, prompt, cap, stop_ids=stop_ids)
        _check(len(body) <= LIMIT)
        return _exchange(address, model, deadline_ns, stop, body, cap, stop_ids=stop_ids)
    except Exception as exc:
        unsupported = isinstance(exc, UnsupportedStream)
        expired = (
            isinstance(exc, TimeoutError)
            or (isinstance(stop, threading.Event) and stop.is_set())
            or (type(deadline_ns) is int and time.perf_counter_ns() >= deadline_ns)
        )
    # Discard the original exception context, including any body or model text.
    if expired:
        raise TimeoutError("concurrent request expired or cancelled")
    if unsupported:
        raise UnsupportedStream("missing token identity or separate timing events")
    raise ValueError("invalid concurrent request or response")


def request(address, model, prompt, *, max_tokens, deadline_ns, stop, stop_ids=None):
    return _call(address, model, deadline_ns, stop, (prompt, max_tokens), stop_ids=stop_ids)


def identity(address, model, *, deadline_ns):
    return _call(address, model, deadline_ns, threading.Event())

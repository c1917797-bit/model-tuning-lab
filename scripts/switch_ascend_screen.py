"""Multiplex a trusted synchronous vLLM V1 engine over the existing screening callbacks.

One driver thread owns add_request, step, abort_request and the busy checks.
Use a fresh instance per activation. The caller owns engine launch and teardown.
"""

from copy import deepcopy
from hashlib import sha256
from queue import Empty, Queue
import threading
import time
import uuid

import switch_rewrite_vllm as vllm
from switch_traffic import distribution
from switch_trial import digest, require
from switch_tuning import bound_sha


def _inputs(case, refs, prompts):
    mix = distribution(case)
    require(len(refs) == len(prompts) == len(mix), "missing screening workload")
    entries = {}
    for i, (workload, spec, group, texts) in enumerate(zip(case["workloads"], mix, refs, prompts)):
        require(
            type(group) is list
            and type(texts) in (list, tuple, dict)
            and len(texts) == len(group) == spec["concurrency"]
            and type(workload["output_tokens"]) is int
            and workload["output_tokens"] >= 2
            and type(workload["input_tokens"]) is int
            and workload["input_tokens"] > 0,
            "invalid screening shape",
        )
        for j, ref in enumerate(group):
            key = ref["id"]
            text = texts[key] if isinstance(texts, dict) else texts[j]
            require(
                type(key) in (str, int)
                and str(key).strip()
                and (i, key) not in entries
                and type(text) is str
                and text
                and sha256(text.encode("utf-8")).hexdigest() == ref["prompt_sha256"]
                and bound_sha(ref["answer_sha256"]),
                "missing or altered raw screening prompt or reference",
            )
            entries[i, key] = (
                j,
                text,
                deepcopy(ref),
                workload["input_tokens"],
                workload["output_tokens"],
            )
    return entries


def _encoded(case, references, prompts, encoder):
    for (group, _), (slot, text, ref, width, _) in _inputs(case, references, prompts).items():
        encoded = encoder.encode(text, add_special_tokens=False)
        ids = vllm._ids(getattr(encoded, "ids", encoded))
        require(
            len(ids) == width,
            f"screen group {group} slot {slot} needs {width} input tokens, got {len(ids)}",
        )
        yield group, text, ref["prompt_sha256"], encoded, ids


def check_inputs(case, references, prompts, encoder):
    """Bind the raw screening corpus before admission. No padding or truncation."""
    pins = {}
    for _, _, prompt, _, ids in _encoded(case, references, prompts, encoder):
        pin = digest(ids)
        require(pins.setdefault(prompt, pin) == pin, "inconsistent screening tokens")
    return pins


def preflight(root, case, references, prompts, metadata):
    """Use the tokenizer version and sidecars from the verified fixed workload."""
    from switch_ascend_cohort_source import _encoder

    try:
        encoder = _encoder(root, case, metadata)[0]
    except ValueError as exc:
        raise ValueError("different screening tokenizer or metadata") from exc
    return check_inputs(case, references, prompts, encoder)


def check_profile_inputs(case, references, prompts, encoder, metadata):
    """Return one lossless diagnostic sequence per reviewed slot, in reference order."""
    import switch_rewrite_dataset as fixed

    require(type(metadata) is dict, "missing profile tokenizer metadata")
    vocab, requests = metadata.get("vocab_size"), metadata.get("requests")
    require(
        type(vocab) is int
        and vocab > 0
        and type(requests) is dict
        and requests
        and all(
            type(row) is dict
            and bound_sha(row.get("input_ids_sha256"))
            and bound_sha(row.get("prompt_sha256"))
            for row in requests.values()
        ),
        "missing fixed tokenizer or request identities",
    )
    reserved = {sha256(s.encode("utf-8")).hexdigest() for s in fixed.corpus().values()}
    reserved.update(row["prompt_sha256"] for row in requests.values())
    fixed_ids = {row["input_ids_sha256"] for row in requests.values()}
    pins, seen = {}, set()
    groups = [[] for _ in references]
    for group, text, prompt, encoded, ids in _encoded(case, references, prompts, encoder):
        require(all(t < vocab for t in ids), "profile ID outside target vocabulary")
        sequence = list(ids)
        require(
            not encoded.overflowing
            and encoded.attention_mask == [1] * len(sequence)
            and encoded.special_tokens_mask == [0] * len(sequence)
            and encoder.decode(sequence, skip_special_tokens=False) == text,
            "lossy profile encoding, padding, truncation or token insertion",
        )
        pin = digest(sequence)
        require(prompt not in reserved and pin not in fixed_ids, "fixed profile overlap")
        require(prompt not in pins and pin not in seen, "duplicate profile prompt or sequence")
        pins[prompt] = pin
        seen.add(pin)
        groups[group].append(sequence)
    return pins, groups


def profile_inputs(root, case, references, prompts, metadata):
    """Encode screening and profile inputs once using the reviewed target sidecars."""
    from switch_ascend_cohort_source import _encoder, local, tokens

    root = local._local(root)
    encoder, _, hashes, _ = _encoder(root, case, metadata)
    require(
        type(metadata) is dict
        and metadata.get("tokenizer_json_sha256") == hashes["tokenizer.json"],
        "different profile tokenizer JSON",
    )
    result = check_profile_inputs(case, references, prompts, encoder, metadata)
    require(tokens.checkpoint._read(root)[1] == hashes, "profile tokenizer changed during encoding")
    return result


class _Request:
    def __init__(self, src, deadline, stop):
        self.slot, self.text, self.ref, self.width, self.limit = src
        self.deadline, self.stop = deadline, stop
        self.output = Queue()
        self.id = uuid.uuid4().hex
        self.tokens = ()
        self.cached = None

    def check(self):
        require(
            not self.stop.is_set() and time.perf_counter_ns() < self.deadline,
            "expired screening request",
        )


class Screen:
    """Context-managed stream(i, key, sid, deadline_ns, stop) for joint evidence collection."""

    def __init__(
        self,
        engine,
        *,
        case,
        references,
        prompts,
        sample_id,
        timeout_s=30,
        input_pins=None,
        admitted=None,
    ):
        require(
            bound_sha(sample_id) and type(timeout_s) in (float, int) and 0 < timeout_s <= 3600,
            "invalid screening arm",
        )
        self.engine, self.sid, self.timeout = engine, sample_id, timeout_s
        self.admitted = admitted
        self.stops = vllm._ids(engine.stop_ids)
        require(len(self.stops) == len(set(self.stops)), "repeated stop ids")
        self.arrival = case.get("traffic") is not None
        self.entries = _inputs(case, references, prompts)
        self.input_pins = deepcopy(input_pins)
        if input_pins is not None:
            require(
                self.input_pins.keys() == {r[2]["prompt_sha256"] for r in self.entries.values()}
                and all(map(bound_sha, self.input_pins.values())),
                "incomplete screening token map",
            )
        self.widths = [len(group) for group in references]
        self.used = set()
        self.completed = set()
        self.group = None
        self.requests = Queue()
        self.active = {}
        self.halt = threading.Event()
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.failure = None
        self.driver = threading.Thread(target=self._drive, name="switch-screen")
        self.live = False

    def __enter__(self):
        require(not self.live and self.driver.ident is None, "screen cannot be reused")
        self.driver.start()
        self.ready.wait()
        if self.failure:
            self.driver.join()
            raise self.failure
        self.live = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.live = False
        self.halt.set()
        self.requests.put(None)
        # Never let the owning context unload an engine while a call is in progress.
        # Its supervisor must enforce the deadline for a blocked native call.
        self.driver.join()
        if self.failure and exc is None:
            raise self.failure

    def stream(self, i, key, sid, deadline, stop):
        with self.lock:
            require(
                self.live
                and sid == self.sid
                and not self.halt.is_set()
                and type(i) is int
                and type(key) in (int, str)
                and (i, key) in self.entries
                and (i, key) not in self.used
                and type(deadline) is int
                and (self.arrival or self.group in (None, i)),
                "inactive, duplicate or wrong screening request",
            )
            self.group = i
            self.used.add((i, key))
            req = _Request(
                self.entries[i, key],
                min(deadline, time.perf_counter_ns() + int(self.timeout * 1e9)),
                stop,
            )
            req.group = i
            req.check()
            self.requests.put(req)
        done = False
        try:
            while not done:
                req.check()
                if self.failure:
                    raise RuntimeError("screen driver failed") from self.failure
                require(not self.halt.is_set(), "screen driver stopped")
                try:
                    event = req.output.get(timeout=0.01)
                except Empty:
                    continue
                req.check()
                done = "finish" in event
                if done:
                    with self.lock:
                        self.completed.add((i, key))
                yield event
        finally:
            if not done:
                self.halt.set()

    def _submit(self, req):
        req.check()
        encoded = self.engine.encode(req.text, add_special_tokens=False)
        req.ids = vllm._ids(getattr(encoded, "ids", encoded))
        require(len(req.ids) == req.width, "different actual screening input length")
        if self.input_pins is not None:
            require(
                digest(req.ids) == self.input_pins[req.ref["prompt_sha256"]],
                "screening token IDs differ from preflight",
            )
        req.params = self.engine.sampling_factory(
            n=1,
            seed=0,
            temperature=0.0,
            max_tokens=req.limit,
            min_tokens=0,
            ignore_eos=False,
            detokenize=True,
            stop_token_ids=list(self.stops),
        )
        vllm._sampling(req.params, req.limit, self.stops)
        # Arm cancellation before add_request in case registration partially succeeds.
        self.active[req.id] = req
        actual = self.engine.add_request(req.id, {"prompt_token_ids": list(req.ids)}, req.params)
        if self.admitted is not None:
            self.admitted(req, actual)

    def _emit(self, item):
        require(
            item.request_id in self.active and len(item.outputs) == 1, "unknown or mixed response"
        )
        req = self.active[item.request_id]
        req.check()
        vllm._sampling(req.params, req.limit, self.stops)
        out = item.outputs[0]
        tokens = vllm._ids(out.token_ids)
        delta = tokens[len(req.tokens) :]
        hits = item.num_cached_tokens
        require(
            vllm._ids(item.prompt_token_ids) == req.ids
            and type(item.finished) is bool
            and type(hits) is int
            and 0 <= hits <= req.width
            and (self.arrival or hits == 0)
            and req.cached in (None, hits)
            and type(out.text) is str
            and delta
            and tokens[: len(req.tokens)] == req.tokens
            and len(tokens) <= req.limit
            and all(t not in self.stops for t in delta[:-1]),
            "changed prompt, cache or non-cumulative screening output",
        )
        req.cached = hits
        reason = out.finish_reason
        require(
            (
                not item.finished
                and reason is None
                and len(tokens) < req.limit
                and tokens[-1] not in self.stops
            )
            or (
                item.finished
                and reason == "stop"
                and tokens[-1] in self.stops
                and getattr(out, "stop_reason", None) in (None, tokens[-1])
            )
            or (item.finished and reason == "length" and len(tokens) == req.limit),
            "invalid screening termination",
        )
        req.tokens = tokens
        if item.finished:
            del self.active[req.id]
            require(digest(tokens) == req.ref["answer_sha256"], "different screening answer")
        for token in delta:
            req.output.put(dict(token_id=token))
        if item.finished:
            final = dict(
                id=req.ref["id"],
                sample_id=self.sid,
                input_tokens=len(req.ids),
                finish=reason,
                prompt_sha256=req.ref["prompt_sha256"],
            )
            if self.arrival:
                final["cached_tokens"] = hits
            req.output.put(final)

    def _drive(self):
        waiting = []
        try:
            require(self.engine.has_unfinished_requests() is False, "engine busy before screening")
            self.ready.set()
            while not self.halt.is_set():
                for req in waiting:
                    req.check()
                for req in self.active.values():
                    req.check()
                try:
                    req = self.requests.get(timeout=0 if self.active else 0.01)
                except Empty:
                    req = None
                if req is not None:
                    waiting.append(req)
                    # All fixed slots enter before step 0. Arrival streams only
                    # admit requests already released by switch_arrival_capture.
                    if self.arrival or len(waiting) == self.widths[self.group]:
                        ordered = waiting if self.arrival else sorted(waiting, key=lambda r: r.slot)
                        for pending in ordered:
                            self._submit(pending)
                        waiting = []
                    continue
                if self.halt.is_set():
                    break
                if self.active:
                    require(self.engine.has_unfinished_requests() is True, "lost screening request")
                    items = self.engine.step()
                    require(
                        type(items) in (list, tuple)
                        and len({item.request_id for item in items}) == len(items),
                        "buffered or repeated screening response",
                    )
                    for item in items:
                        self._emit(item)
                    if not self.active:
                        require(
                            self.engine.has_unfinished_requests() is False, "engine did not drain"
                        )
        except BaseException as exc:
            self.failure = exc
            self.halt.set()
        finally:
            try:
                if self.active:
                    self.engine.abort_request(list(self.active))
                    require(
                        self.engine.has_unfinished_requests() is False, "screen abort did not drain"
                    )
            except BaseException as exc:
                self.failure = exc
            self.ready.set()

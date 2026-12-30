"""Opt-in coordinator for an uncached fixed batch over independent V1 frontends."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from copy import deepcopy
import re
import time

import switch_ascend_engine as launch
from switch_trial import digest, require
from switch_tuning import bound_sha


class Replicas:
    """One serialized controller. Parallel tasks use different control pipes.

    Each Engine owns its own bounded call and reads the same live lease guard.
    Only the caller may acquire or settle the lease, including idle replicas.
    """

    sampling_factory = staticmethod(launch.Engine.sampling_factory)
    _limit = 16

    def __init__(self, meter, job, timeout):
        self.meter, self.job, self.timeout = meter, deepcopy(job), timeout
        self.stop_ids = tuple(job["stops"])
        self.engines = []
        self.ready = self._pool = None
        self.closed = False
        self.release_status, self.close_errors = [], []
        self.routes, self.internal = {}, {}
        self.pipeline = []
        self._used, self._pending = set(), {}
        self._stepped = self._cancelled = False

    @contextmanager
    def _operation(self, *, opening=False):
        require(not self.closed and (opening or self.ready), "inactive replica controller")
        try:
            self.meter.guard()
            require(self.meter.active, "missing replica lease")
            yield
        except BaseException:
            self.close()
            raise

    def _parallel(self, indices, method, *args, **kw):
        # Wait for the bounded per-engine RPCs to finish before another RPC
        # (including shutdown) can use any of their pipes.
        deadline = time.monotonic() + self.timeout
        calls = {
            i: self._pool.submit(getattr(self.engines[i], method), *args, **kw) for i in indices
        }
        wait(calls.values())
        results = {i: task.result() for i, task in calls.items()}
        if time.monotonic() >= deadline:
            raise TimeoutError("replica group response deadline")
        self.meter.guard()
        return results

    def _all(self, method, *args, **kw):
        return list(self._parallel(range(len(self.engines)), method, *args, **kw).values())

    def launch(self):
        require(not self.engines and not self.closed, "replica controller already started")
        with self._operation(opening=True):
            require(
                self.job["options"]["enable_prefix_caching"] is False
                and type(self.timeout) in (float, int)
                and 0 < self.timeout <= 600,
                "need uncached replicas and bounded timeout",
            )
            jobs = launch.partition_jobs(self.job)
            self.engines = [launch.Engine(self.meter, j, self.timeout) for j in jobs]
            self._pool = ThreadPoolExecutor(max_workers=len(jobs))
            self._all("launch")
            self.ready = self._snapshot()
            self._pin = digest(self.ready)
            require(not self.has_unfinished_requests(), "busy replica on launch")
            return self

    def _snapshot(self):
        jobs = launch.partition_jobs(self.job)
        rows = [e.ready for e in self.engines]
        require(
            len(rows) == len(jobs) == self.job["options"]["data_parallel_size"]
            and len(rows) > 1
            and all(type(r["pid"]) is int and r["pid"] > 0 for r in rows)
            and len({r["pid"] for r in rows}) == len(rows)
            and all(
                type(r["eos"]) is int
                and r["eos"] in self.stop_ids
                and r["eos"] == rows[0]["eos"]
                and bound_sha(r["template_sha256"])
                and r["template_sha256"] == rows[0]["template_sha256"]
                and digest(e.job) == digest(j)
                and digest(r["partition"]) == digest(j["partition"])
                and digest(r["observed"]["settings"]) == digest(j["options"])
                and r["observed"]["graph_mode"] == rows[0]["observed"]["graph_mode"]
                for r, e, j in zip(rows, self.engines, jobs)
            ),
            "replica launch, settings, process or tokenizer drift",
        )
        return dict(
            schema="switch-ascend-replicas/v1",
            eos=rows[0]["eos"],
            template_sha256=rows[0]["template_sha256"],
            partitions=[j["partition"] for j in jobs],
            engines=deepcopy(rows),
        )

    def verify(self):
        with self._operation():
            observed = self._all("verify")
            require(
                digest(self._snapshot()) == self._pin == digest(self.ready)
                and digest(observed) == digest(self.ready["engines"]),
                "effective replica group changed",
            )
            return self.ready

    def _same(self, method, *args, **kw):
        with self._operation():
            results = self._all(method, *args, **kw)
            require(all(r == results[0] for r in results), "replica tokenizer drift")
            return results[0]

    def encode(self, *args, **kw):
        return self._same("encode", *args, **kw)

    def decode(self, *args, **kw):
        return self._same("decode", *args, **kw)

    def apply_chat_template(self, *args, **kw):
        return self._same("apply_chat_template", *args, **kw)

    def reset_prefix_cache(self):
        with self._operation():
            require(not self.routes, "cannot reset an unconsumed group")
            return all(r is True for r in self._all("reset_prefix_cache"))

    def has_unfinished_requests(self):
        with self._operation():
            active = {self.routes[rid] for rid in self._pending}
            states = self._all("has_unfinished_requests")
            require(
                all(busy is (i in active) for i, busy in enumerate(states)),
                "lost request or unowned replica work",
            )
            return bool(active)

    def _route(self):
        return len(self.routes) % len(self.engines)

    def _admission_open(self):
        # Fixed batches (including quality groups) are sealed at the first step.
        return not self._stepped

    def add_request(self, rid, prompt, *args, **kw):
        with self._operation():
            require(
                self.ready
                and self._admission_open()
                and not self._cancelled
                and type(rid) is str
                and rid
                and rid not in self._used
                and len(self.routes) < self._limit,
                "duplicate, late or excess replica admission",
            )
            index = self._route()
            self.routes[rid] = index
            self._pending[rid] = tuple(prompt["prompt_token_ids"])
            actual = self.engines[index].add_request(rid, prompt, *args, **kw)
            require(
                type(actual) is str
                and (actual == rid or re.fullmatch(re.escape(rid) + "-[0-9a-f]{8}", actual))
                and actual not in self._used,
                "foreign or repeated internal request",
            )
            self.internal[actual] = rid
            self._used.update((rid, actual))
            return actual

    def step(self):
        with self._operation():
            require(self._pending and not self._cancelled, "no active replica group")
            self._stepped = True
            active = sorted({self.routes[rid] for rid in self._pending})
            results = self._parallel(active, "step")
            if self.job["options"]["pipeline_parallel_size"] > 1:
                self.pipeline.append({i: self.engines[i].last_pipeline for i in active})
            visible = {}
            for replica, rows in results.items():
                for item in rows:
                    rid = item.request_id
                    require(
                        rid in self._pending
                        and rid not in visible
                        and self.routes[rid] == replica
                        and self._pending[rid] == tuple(item.prompt_token_ids)
                        and type(item.num_cached_tokens) is int
                        and item.num_cached_tokens == 0
                        and type(item.finished) is bool,
                        "foreign, cached, changed or repeated replica output",
                    )
                    visible[rid] = item
            for rid, item in visible.items():
                if item.finished:
                    del self._pending[rid]
            return [visible[rid] for rid in self.routes if rid in visible]

    def abort_request(self, ids):
        with self._operation():
            ids = [ids] if isinstance(ids, str) else list(ids)
            require(
                ids and len(ids) == len(set(ids)) and set(ids) <= self.routes.keys(),
                "invalid replica cancellation",
            )
            self._cancelled = True
            for i, engine in enumerate(self.engines):
                active = [rid for rid in ids if rid in self._pending and self.routes[rid] == i]
                if active:
                    engine.abort_request(active)
                    for rid in active:
                        del self._pending[rid]

    def finish_group(self):
        """Called only after all corresponding local worker recorders have drained."""
        with self._operation():
            require(
                self._stepped
                and not self._cancelled
                and not self.has_unfinished_requests()
                and set(self.internal.values()) == self.routes.keys(),
                "cancelled, incomplete or unconsumed replica group",
            )
            self.routes.clear()
            self.internal.clear()
            self.pipeline.clear()
            self._stepped = False

    def _release_one(self, index):
        engine = self.engines[index]
        active = [rid for rid in self._pending if self.routes[rid] == index]
        errors = []
        if active:
            try:
                engine.abort_request(active)
            except BaseException as exc:
                errors.append(("cancel", exc))
        try:
            clean = engine.close() is True
        except BaseException as exc:
            errors.append(("close", exc))
            clean = False
        return clean and not errors, errors

    def close(self):
        if self.closed:
            return False
        self.closed = True
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        if not self.engines:
            return False
        # A slow or failed peer cannot delay the start of sibling cleanup.
        with ThreadPoolExecutor(max_workers=len(self.engines)) as pool:
            results = list(pool.map(self._release_one, range(len(self.engines))))
        for i, (clean, errors) in enumerate(results):
            self.release_status.append(clean)
            for op, exc in errors:
                self.close_errors.append((i, op, type(exc).__name__))
        for _, errors in results:
            for _, exc in errors:
                if not isinstance(exc, Exception):
                    raise exc
        return all(self.release_status)

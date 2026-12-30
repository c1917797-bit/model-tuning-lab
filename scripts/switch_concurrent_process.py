"""Own one private serving process and proxy its observation outside request timing."""

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import multiprocessing as mp
import os
import signal
import sys
import threading
import time

import switch_rewrite_engine as engine
from switch_probe import endpoint
from switch_rewrite_dataset import corpus
from switch_trial import digest, require
from switch_tuning import bound_sha


_NS = 10**9
_BINDINGS = ("request_sha256", "prompt_sha256", "input_ids_sha256", "stream_sha256")


def _left(deadline):
    remaining = deadline - time.perf_counter_ns()
    if remaining <= 0:
        raise TimeoutError("service control deadline")
    return remaining / _NS


def _visible(spec):
    require(
        spec["physical"] == os.environ.get("ASCEND_VISIBLE_DEVICES")
        and spec["visible"] == os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "different serving device visibility",
    )


def _watch(hard, expiry):
    """Runs even while the parent is sending HTTP requests or has disappeared."""
    parent = mp.parent_process()
    while parent is not None and parent.is_alive():
        left = min(hard - time.perf_counter_ns(), expiry - time.time_ns())
        if left <= 0:
            break
        time.sleep(min(left / _NS, 0.1))
    _terminate_group()


def _terminate_group():
    if os.name == "posix" and os.getpid() == os.getsid(0) == os.getpgrp():
        os.killpg(os.getpid(), signal.SIGKILL)
    os._exit(124)


def _abort(context):
    context.__exit__(RuntimeError, RuntimeError("cancelled observation"), None)


def _serve(pipe, spec, patch, hard, offset):
    from switch_concurrent_app import Application
    from switch_concurrent_frontend import observe

    app = context = tap = None
    prompts = None
    dirty = False
    try:
        while True:
            command, args = pipe.recv()
            try:
                reply = None
                if command == "start" and app is None:
                    _visible(spec)
                    _left(hard - spec["cleanup_s"] * _NS)
                    app = Application(spec, patch=patch, hard_deadline_ns=hard)
                    start = app.start()
                    reply = (start, app.base_url, app.model)
                elif command == "state" and app is not None:
                    _visible(spec)
                    reply = (app.state(), app.base_url, app.model)
                elif command == "observe" and app is not None and context is None:
                    prompts = corpus()
                    incoming = observe(
                        app,
                        spec["source"],
                        start,
                        max_tokens=spec["max_tokens"],
                        patch_sha256=spec["patch_sha256"],
                        stop_ids=spec.get("stop_ids"),
                        deadline_ns=args + offset,
                    )
                    tap = incoming.__enter__()
                    context = incoming
                elif command == "begin" and context is not None:
                    tap.begin()
                elif command == "seal" and context is not None:
                    rows, deadline = args
                    batch = {r["request_sha256"]: prompts[r["request_sha256"]] for r in rows}
                    require(
                        len(batch) == len(rows)
                        and all(
                            sha256(text.encode()).hexdigest() == r["prompt_sha256"]
                            for text, r in zip(batch.values(), rows)
                        ),
                        "changed request binding",
                    )
                    tap.seal(batch, rows, deadline + offset)
                elif command in ("restore", "abort") and context is not None:
                    closing, context = context, None
                    if command == "abort":
                        _abort(closing)
                    else:
                        closing.__exit__(None, None, None)
                        reply = tap.record
                    tap = prompts = None
                elif command == "release" and app is not None and context is None:
                    closing, app = app, None
                    reply = closing.release()
                    require(not dirty, "unconfirmed serving observer rollback")
                else:
                    raise ValueError("invalid serving transition")
                pipe.send(("ok", reply))
            except BaseException as exc:
                if command in ("restore", "abort", "observe"):
                    dirty = True
                pipe.send(("timeout" if isinstance(exc, TimeoutError) else "error", None))
                if command in ("release", "start"):
                    return False
            if command == "release":
                return True
    finally:
        try:
            if context is not None:
                _abort(context)
        finally:
            if app is not None:
                app.release()


def _child(pipe, spec, patch, hard, wall):
    clean = False
    try:
        if os.name == "posix":
            os.setsid()
        # Older Windows test interpreters use a different QPC offset per process.
        offset = (
            time.perf_counter_ns() + wall - time.time_ns() - hard
            if sys.platform == "win32" and sys.version_info < (3, 10)
            else 0
        )
        hard += offset
        threading.Thread(target=_watch, args=(hard, spec["expires_unix_ns"]), daemon=True).start()
        with open(os.devnull, "wb") as silent:
            for fd in (1, 2):
                os.dup2(silent.fileno(), fd)
        pipe.send(("ok", os.getpid()))
        clean = _serve(pipe, spec, patch, hard, offset)
    except BaseException:
        # Never forward a framework exception, traceback, model path or request text.
        try:
            pipe.send(("error", None))
        except (EOFError, OSError):
            pass
    finally:
        pipe.close()
        if not clean:
            _terminate_group()


class _Tap:
    def __init__(self, owner, deadline):
        self.owner, self.deadline, self.record = owner, deadline, None

    def begin(self):
        require(self.owner.observing is self, "expired observation")
        self.owner._call("begin", None, self.deadline)

    def seal(self, batch, rows, deadline):
        require(
            self.owner.observing is self
            and type(deadline) is int
            and deadline <= self.deadline
            and len(batch) == len(rows) > 0,
            "changed serving deadline or cohort",
        )
        pins = [{k: row[k] for k in _BINDINGS} for row in rows]
        require(
            all(
                all(map(bound_sha, row.values()))
                and key == row["request_sha256"]
                and sha256(text.encode()).hexdigest() == row["prompt_sha256"]
                for (key, text), row in zip(batch.items(), pins)
            ),
            "changed serving request",
        )
        if self.owner.spec.get("stop_ids") is not None:
            for pin, row in zip(pins, rows):
                require(
                    bound_sha(row["answer_sha256"])
                    and type(row["tokens"]) is int
                    and 0 < row["tokens"] <= self.owner.spec["max_tokens"]
                    and type(row["stop_id"]) is int
                    and row["stop_id"] in self.owner.spec["stop_ids"]
                    and row["finish"] == "stop",
                    "unbound completion",
                )
                pin.update({k: row[k] for k in ("answer_sha256", "tokens", "stop_id", "finish")})
        self.owner._call("seal", (pins, deadline), deadline)


class Session:
    """Single-use, scheduler-owned handle. Construction creates no process or listener."""

    def __init__(self, spec, *, patch, hard_deadline_ns):
        self.spec, self.patch = deepcopy(spec), patch
        self.owner = os.getpid()
        self.proc = self.pipe = self.base_url = self.opened = self.timer = None
        self.closed = self.observing = False
        self.seen = set()
        self.model = spec["model"]
        require(
            type(hard_deadline_ns) is int
            and type(spec["cleanup_s"]) is int
            and spec["cleanup_s"] > 0
            and type(spec["expires_unix_ns"]) is int
            and (
                (patch is None and spec["patch_sha256"] is None)
                or (callable(patch) and bound_sha(spec["patch_sha256"]))
            ),
            "invalid serving supervisor",
        )
        self.hard = hard_deadline_ns
        self.deadline = self.hard - spec["cleanup_s"] * _NS

    def _check(self):
        require(os.getpid() == self.owner and not self.closed, "foreign or closed serving session")

    def _receive(self, deadline):
        if not self.pipe.poll(_left(deadline)):
            raise TimeoutError("service response deadline")
        status, reply = self.pipe.recv()
        if status == "timeout":
            raise TimeoutError("service operation deadline")
        require(status == "ok", "service operation failed")
        _left(deadline)
        return reply

    def _call(self, op, args, deadline):
        self._check()
        require(self.proc is not None and self.proc.is_alive(), "service process not live")
        try:
            _left(deadline)
            self.pipe.send((op, args))
            return self._receive(deadline)
        except (TimeoutError, EOFError, OSError) as exc:
            self._stop()
            if isinstance(exc, TimeoutError):
                raise TimeoutError("service operation deadline") from None
            raise RuntimeError("lost serving supervisor") from None

    def _kill(self, p):
        require(os.getpid() == self.owner and self.proc is p, "foreign serving owner")
        if p.is_alive():
            try:
                if os.name == "posix" and os.getsid(p.pid) == os.getpgid(p.pid) == p.pid:
                    os.killpg(p.pid, signal.SIGKILL)
                else:
                    p.kill()
            except ProcessLookupError:
                pass

    def _stop(self):
        require(os.getpid() == self.owner, "foreign serving owner")
        self.closed = True
        if self.pipe is not None:
            self.pipe.close()
        p = self.proc
        if p is None or not p.pid:
            return
        if p.is_alive():
            grace = min(self.spec["cleanup_s"], (self.hard - time.perf_counter_ns()) / _NS - 0.1)
            p.join(max(0, grace))
        if p.is_alive():
            self._kill(p)
            p.join(max(0, min(1, (self.hard - time.perf_counter_ns()) / _NS)))
        if self.timer is not None:
            self.timer.cancel()

    def start(self):
        self._check()
        require(self.proc is None, "serving session already started")
        _visible(self.spec)
        wall = time.time_ns() + self.hard - time.perf_counter_ns()
        require(wall <= self.spec["expires_unix_ns"], "service exceeds grant")
        _left(self.deadline)
        ctx = mp.get_context("spawn")
        self.pipe, remote = ctx.Pipe()
        self.proc = ctx.Process(
            target=_child, args=(remote, self.spec, self.patch, self.hard, wall)
        )
        try:
            self.proc.start()
            remote.close()
            pid = self._receive(self.deadline)
            require(
                pid == self.proc.pid
                and (os.name != "posix" or os.getsid(pid) == os.getpgid(pid) == pid),
                "unverified service process",
            )
            # A stalled extension in the child may retain its GIL. Enforce the
            # same hard stop independently in the owning controller.
            self.timer = threading.Timer(_left(self.hard), self._kill, (self.proc,))
            self.timer.daemon = True
            self.timer.start()
            start, self.base_url, model = self._call("start", None, self.deadline)
            endpoint(self.base_url)
            require(model == self.model, "changed serving alias")
            engine._launch(
                start,
                self.spec["arm"],
                self.spec["sample_sha256"],
                engine.settings(self.spec["config"], self.spec["chunked_prefill"]),
                self.seen,
            )
            self.opened = deepcopy(start)
            return start
        except BaseException as exc:
            self._stop()
            if isinstance(exc, TimeoutError):
                raise TimeoutError("service startup deadline") from None
            raise RuntimeError("service startup failed") from None
        finally:
            remote.close()

    def state(self):
        current, url, model = self._call("state", None, self.deadline)
        require(
            url == self.base_url and model == self.model and digest(current) == digest(self.opened),
            "changed serving process state",
        )
        return current

    @contextmanager
    def observe(self, source, start, *, max_tokens, patch_sha256, deadline_ns, stop_ids=None):
        self._check()
        require(
            not self.observing
            and self.opened is not None
            and digest(start) == digest(self.opened)
            and digest(source) == digest(self.spec["source"])
            and type(max_tokens) is int
            and max_tokens == self.spec["max_tokens"]
            and digest(stop_ids) == digest(self.spec.get("stop_ids"))
            and patch_sha256 == self.spec["patch_sha256"]
            and type(deadline_ns) is int
            and deadline_ns <= self.deadline,
            "different serving observation",
        )
        self._call("observe", deadline_ns, deadline_ns)
        self.observing = tap = _Tap(self, deadline_ns)
        try:
            yield tap
        except BaseException:
            self._call("abort", None, self.hard)
            raise
        else:
            tap.record = self._call("restore", None, deadline_ns)
        finally:
            self.observing = False

    def release(self):
        self._check()
        try:
            require(self.opened is not None and not self.observing, "invalid service release")
            result = self._call("release", None, self.hard)
            self.proc.join(_left(self.hard))
            require(self.proc.exitcode == 0, "serving process did not exit cleanly")
            if os.name == "posix":
                try:
                    os.killpg(self.proc.pid, 0)
                except ProcessLookupError:
                    pass
                else:
                    raise RuntimeError("serving process group still active")
            engine._exit(self.opened, result, self.seen)
            _left(self.hard)
            return result
        finally:
            self._stop()

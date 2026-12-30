"""A spawned fake application. No network, framework, weights or device access."""

from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_concurrent_process as process
    from switch_concurrent_process import _child as child, digest


class _Application:
    def __init__(self, spec, *, patch, hard_deadline_ns):
        self.spec = spec
        self.model = spec["model"]
        self.base_url = "http://127.0.0.1:65530/v1"
        self.pending = False
        self.end = hard_deadline_ns

    def start(self):
        if self.spec.get("fault") == "boot":
            raise RuntimeError("PRIVATE STARTUP EXCEPTION")
        spec = self.spec
        sid = spec["sample_sha256"]
        self.live = dict(
            arm=spec["arm"],
            config=spec["config"],
            chunked_prefill=True,
            sample_sha256=sid,
            measurement_purpose="benchmark",
            prefix_cache=False,
            apply_chat_template=False,
            add_special_tokens=False,
            profiling=False,
            quiescent=True,
            released=False,
            ranks=[
                dict(
                    rank=0,
                    replica=0,
                    lane=0,
                    stage=0,
                    arm_sha256=digest(spec["arm"]),
                    sample_sha256=sid,
                    settings_sha256=process.engine.settings(spec["config"], True),
                    activation_sha256=digest(["worker", os.getpid()]),
                    before_sha256=digest("original"),
                    quiescent=True,
                )
            ],
        )
        self.live["activation_sha256"] = digest(self.live)
        return self.live

    def state(self):
        if self.spec.get("fault") == "hang":
            time.sleep(20)
        return self.live

    def release(self):
        if self.pending:
            raise AssertionError("not restored")
        if self.spec.get("fault") == "release":
            raise RuntimeError("PRIVATE RELEASE EXCEPTION")
        return dict(
            sample_sha256=self.spec["sample_sha256"],
            activation_sha256=self.live["activation_sha256"],
            quiescent=True,
            released=True,
            ranks=[
                dict(
                    rank=0,
                    activation_sha256=self.live["ranks"][0]["activation_sha256"],
                    after_sha256=digest("original"),
                    release_sha256=digest("release"),
                    released=True,
                    peak_bytes=3,
                )
            ],
        )


@contextmanager
def _observe(app, source, start, *, max_tokens, patch_sha256, deadline_ns, stop_ids=None):
    assert stop_ids == app.spec.get("stop_ids")
    assert app.live == start and source == app.spec["source"] and patch_sha256 is None
    assert max_tokens == 16 and time.perf_counter_ns() < deadline_ns < app.end
    app.pending = True

    class _Tap:
        record = dict(pid=os.getpid(), observed=[], restored=False)

        def begin(self):
            self.started = True

        def seal(self, batch, rows, deadline):
            assert self.started and deadline <= deadline_ns
            expected = set(process._BINDINGS)
            if stop_ids is not None:
                expected.update(["answer_sha256", "tokens", "finish", "stop_id"])
                assert all(row["stop_id"] in stop_ids for row in rows)
            assert all(row.keys() == expected for row in rows)
            assert all(text.startswith("<|im_start|>system") for text in batch.values())
            self.record["observed"].append(list(batch))
            self.started = False

    tap = _Tap()
    try:
        yield tap
    finally:
        app.pending = False
        if app.spec.get("fault") == "restore":
            raise RuntimeError("PRIVATE RESTORE EXCEPTION")
        tap.record["restored"] = True


def _fake_child(*args):
    with patch.dict(
        sys.modules,
        {
            "switch_concurrent_app": SimpleNamespace(Application=_Application),
            "switch_concurrent_frontend": SimpleNamespace(observe=_observe),
        },
    ):
        child(*args)


class Process(unittest.TestCase):
    def setUp(self):
        self.spec = dict(
            name="new_native",
            arm=dict(devices=1),
            config=dict(tp=1, pp=1, dp=1),
            chunked_prefill=True,
            sample_sha256=digest("fixture"),
            source=dict(opaque=True),
            max_tokens=16,
            model="alias",
            patch_sha256=None,
            physical=None,
            visible=None,
            cleanup_s=2,
            timeout_s=2,
            expires_unix_ns=time.time_ns() + 60 * 10**9,
        )
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"):
            os.environ.pop(key, None)
        for change in (
            patch.object(process, "_child", _fake_child),
            patch.object(sys, "path", [SCRIPTS, *sys.path]),
        ):
            change.start()
            self.addCleanup(change.stop)

    def session(self, **kw):
        s = process.Session(
            dict(self.spec, **kw), patch=None, hard_deadline_ns=time.perf_counter_ns() + 15 * 10**9
        )
        self.assertIsNone(s.proc)
        self.addCleanup(s._stop)
        return s

    def observe(self, s, **kw):
        return s.observe(
            self.spec["source"],
            s.opened,
            max_tokens=16,
            patch_sha256=None,
            deadline_ns=kw.get("deadline_ns", s.deadline),
            stop_ids=kw.get("stop_ids"),
        )

    def test_spawn_binds_response_and_eos_but_drops_unrelated_text(self):
        stops = [3, 2]
        s = self.session(stop_ids=stops)
        s.start()
        with self.assertRaises(ValueError):
            with self.observe(s, stop_ids=[2]):
                self.fail("unreviewed stop IDs")
        key, text = next(iter(process.corpus().items()))
        row = dict(
            request_sha256=key,
            prompt_sha256=sha256(text.encode()).hexdigest(),
            input_ids_sha256=digest([key]),
            stream_sha256=digest("sse"),
            tokens=2,
            finish="stop",
            answer_sha256=digest([4, 3]),
            stop_id=3,
            extra="must stay in the parent",
        )
        with self.observe(s, stop_ids=stops) as tap:
            tap.begin()
            with self.assertRaises(ValueError):
                tap.seal({key: text}, [dict(row, stop_id=4)], s.deadline)
            tap.seal({key: text}, [row], s.deadline)
        self.assertEqual(tap.record["observed"], [[key]])
        s.release()

    def test_spawn_and_seal_only_physical_bindings(self):
        s = self.session()
        initial = s.start()
        self.assertNotEqual(s.proc.pid, os.getpid())
        self.assertEqual(s.state(), initial)
        self.assertEqual(s.base_url, "http://127.0.0.1:65530/v1")
        data = process.corpus()
        with self.observe(s) as t:
            for n in (1, len(data)):
                batch = dict(list(data.items())[:n])
                rows = [
                    dict(
                        request_sha256=k,
                        prompt_sha256=sha256(text.encode()).hexdigest(),
                        input_ids_sha256=digest([k]),
                        stream_sha256=digest([i]),
                        extra="unused",
                    )
                    for i, (k, text) in enumerate(batch.items())
                ]
                t.begin()
                t.seal(batch, rows, s.deadline)
        self.assertEqual(
            t.record, dict(pid=s.proc.pid, restored=True, observed=[list(data)[:1], list(data)])
        )
        with self.assertRaises(ValueError):
            t.begin()
        end = s.release()
        self.assertTrue(end["released"])
        self.assertEqual(s.proc.exitcode, 0)
        with self.assertRaises(ValueError):
            s.state()
        with self.assertRaises(ValueError):
            s.release()

    def test_aborted_observation_restores_and_foreign_owner_cannot_close(self):
        s = self.session()
        s.start()
        with patch.object(process.os, "getpid", return_value=-5):
            with self.assertRaises(ValueError):
                s.release()
        with self.assertRaisesRegex(ValueError, "changed serving request"):
            with self.observe(s) as t:
                t.begin()
                t.seal(
                    {"wrong": "PRIVATE"},
                    [{k: digest("different") for k in process._BINDINGS}],
                    s.deadline,
                )
        self.assertTrue(s.release()["released"])

    def test_deadlines_and_visibility(self):
        for change in (dict(visible="different"), dict(expires_unix_ns=time.time_ns())):
            s = self.session(**change)
            with self.assertRaises(ValueError):
                s.start()
            self.assertIsNone(s.proc)
        s = self.session(fault="hang")
        s.start()
        s.deadline = time.perf_counter_ns() + 100_000_000
        with self.assertRaises(TimeoutError):
            s.state()
        self.assertFalse(s.proc.is_alive())
        with self.assertRaises(ValueError):
            s.release()

    def test_private_exceptions_do_not_cross_the_pipe(self):
        for fault in ("boot", "release"):
            s = self.session(fault=fault)
            with self.assertRaises((ValueError, RuntimeError)) as exc:
                s.start()
                s.release()
            self.assertNotIn("PRIVATE", str(exc.exception))
            self.assertFalse(s.proc.is_alive())

    def test_bad_restore_cannot_certify_worker_exit(self):
        s = self.session(fault="restore")
        s.start()
        with self.assertRaises(ValueError):
            with self.observe(s) as tap:
                tap.begin()
        with self.assertRaises(ValueError):
            s.release()
        self.assertFalse(s.proc.is_alive())

    def test_idle_controller_still_has_a_hard_stop(self):
        s = process.Session(
            dict(self.spec, cleanup_s=1),
            patch=None,
            hard_deadline_ns=time.perf_counter_ns() + 5 * 10**9,
        )
        self.addCleanup(s._stop)
        s.start()
        # No release or other control traffic during the remaining session.
        s.proc.join(7)
        self.assertFalse(s.proc.is_alive())
        self.assertNotEqual(s.proc.exitcode, 0)
        with self.assertRaises(ValueError):
            s.release()


if __name__ == "__main__":
    unittest.main()

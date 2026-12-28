"""Cold ADD races in the standalone intake, using a deterministic FIFO interleaving."""
from cut356 import BASE, render
import unittest
from unittest.mock import patch

from test_cold305 import add, engine, load
from test_idle315 import CheckedQueue


RC4 = (BASE / "src/q38_weave/intake.py").read_bytes()


class FirstUnlock:
    """Deliver one queued message just after the consumer releases the lock."""

    def __init__(self, inbox, message):
        self.inbox, self.lock, self.message = inbox, inbox.mutex, message
        self.fired = False

    def __enter__(self):
        return self.lock.__enter__()

    def __exit__(self, *args):
        empty = not self.inbox.queue
        self.inbox.mutex = self.lock
        self.lock.__exit__(*args)
        if not empty:
            raise AssertionError("expected an empty first observation")
        self.fired = True
        self.inbox.put_nowait(self.message)


def arm_boundary(e, a, b):
    q = e.input_queue
    hook = FirstUnlock(q, b)
    dispatch = e._handle_client_request

    def arm(*item):
        dispatch(*item)
        if item[1] is a[1]:
            q.mutex = hook

    e._handle_client_request = arm
    return hook


def arrival(source, when, *, pending_abort=False):
    """Only change when the same second request becomes visible."""
    e = engine(load(source))
    e.input_queue = q = CheckedQueue()
    a, b = add(), add(2)
    if pending_abort:
        e.aborts_queue.put_nowait("pending")
    if when == "between":
        hook = arm_boundary(e, a, b)
    e.run(*((a, b) if when == "ready" else (a,)))
    if when == "between" and not hook.fired:
        raise AssertionError("missing queue observation after the first ADD")
    if when == "late":
        q.put_nowait(b)
    first = e.states[0][0]
    if q.qsize() != 2 - first:
        raise AssertionError("non-conserving first step")
    e.run()
    if (e.order != [a, b] or not q.empty() or q.blocking != 1
            or e.states[1] != (2 - first, False)):
        raise AssertionError("lost, reordered or delayed input")
    return first


def first_widths(source):
    return [arrival(source, t) for t in ("ready", "between", "late")]


class Cut(unittest.TestCase):
    def test_archived_rc4_race(self):
        self.assertEqual(first_widths(RC4), [1, 2, 1])

    def test_first_width_is_stable(self):
        self.assertEqual(first_widths(render()), [1, 1, 1])

    def test_abort_takes_precedence_after_empty_observation(self):
        self.assertEqual(arrival(render(), "between", pending_abort=True), 2)

    def test_boundary_peer_is_checked_before_admission(self):
        m = load(render())
        a = add()
        for b, eligible in ((add(2), True), (add(2, client=1), False),
                            (add(2, first=18), False), (add(), False),
                            (add(2, n=224), False), (add(2, cache_salt="private"), False),
                            (("UTILITY", None), False), (("SHUTDOWN", None), False),
                            (("ABORT", None), False)):
            with self.subTest(kind=b[0], eligible=eligible):
                e = engine(m)
                e.input_queue = CheckedQueue()
                hook = arm_boundary(e, a, b)
                e.run(a)
                self.assertTrue(hook.fired)
                self.assertEqual(e._weave_intake.cold_activated, eligible)
                self.assertEqual(e.states, [(1 + int(b[0] == "add" and not eligible), eligible)])
                self.assertEqual(list(e.input_queue.queue), [b] if eligible else [])
                if eligible:
                    self.assertEqual(e.order, [a])
                    e.run()
                self.assertEqual(e.order, [a, b])
                self.assertTrue(e.input_queue.empty())
                self.assertEqual(e.input_queue.blocking, 1)

    def test_control_just_after_peer_confirmation(self):
        m = load(render())
        original = m._cold_neighbor
        for name in ("UTILITY", "SHUTDOWN", "ABORT"):
            with self.subTest(control=name):
                e = engine(m)
                e.input_queue = CheckedQueue()
                a, b, control = add(), add(2), (name, None)
                sent = []

                def inject(*args, **kwargs):
                    match = original(*args, **kwargs)
                    if match and not sent:
                        self.assertFalse(e.input_queue.mutex.locked())
                        sent.append(control)
                        # ABORT here is a FIFO event alone, with an empty aborts_queue.
                        e.input_queue.put_nowait(control)
                    return match

                with patch.object(m, "_cold_neighbor", inject):
                    e.run(a, b)
                self.assertEqual(sent, [control])
                self.assertEqual(e.order, [a, b, control])
                self.assertEqual(e.states, [(2, False)])
                self.assertTrue(e.input_queue.empty())
                self.assertFalse(e._weave_intake.cold_activated)

    def test_idle_control_cold_pair_and_tail(self):
        m = load(render())
        utility, a, b, c = ("UTILITY", None), add(), add(2), add(3)
        for items in ((utility, a), (utility, a, b, c)):
            e = engine(m)
            e.input_queue = CheckedQueue()
            e.run(*items)
            self.assertEqual(e.order, [utility, a])
            self.assertEqual(list(e.input_queue.queue), list(items[2:]))
            self.assertEqual(e.states, [(1, len(items) > 2)])
            if len(items) > 2:
                e.run()
                self.assertEqual(e.states[-1], (2, False))
            self.assertEqual(e.input_queue.blocking, 2)
            self.assertEqual(e.order, list(items))
            self.assertTrue(e.input_queue.empty())

    def test_pending_controls_unrelated_peers_and_shortcuts(self):
        m = load(render())
        a, b, utility, abort = add(), add(2), ("UTILITY", None), ("abort", None)
        for rows in ((a, utility, b), (a, b, abort), (abort, a, b),
                     (a, add(2, client=1)), (a, add(2, first=18)),
                     (a, a), (a, add(2, cache_salt="private")),
                     (add(n=224), b), (add(n=32768), add(2, n=32768))):
            e = engine(m)
            e.input_queue = CheckedQueue()
            e.run(*rows)
            self.assertEqual(e.order, list(rows))
            self.assertEqual(e.states, [(2, False)])
        e = engine(m)
        e.aborts_queue.put_nowait("pending")
        e.run(a, b)
        self.assertEqual(e.order, [a, b])
        self.assertEqual(e.states, [(2, False)])

    def test_control_during_peer_hash(self):
        m = load(render())
        e = engine(m)
        a, b, ctrl = add(), add(2), ("UTILITY", None)
        original, injected = m._short_key, []

        def hash_peer(req, block):
            self.assertFalse(e.input_queue.mutex.locked())
            if req is b[1][0] and not injected:
                injected.append(ctrl)
                e.input_queue.put_nowait(ctrl)
            return original(req, block)

        with patch.object(m, "_short_key", hash_peer):
            e.run(a, b)
        self.assertEqual(e.order, [a, b, ctrl])
        self.assertEqual(e.states, [(2, False)])


if __name__ == "__main__":
    unittest.main()

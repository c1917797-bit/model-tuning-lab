"""Exercise the stdlib HTTP parser over in-memory sockets. No listeners or network."""

import hashlib
import io
import json
from pathlib import Path
import socket
import sys
import threading
import time
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_concurrent_client as client
    from switch_trial import digest


MODEL = "fixture/alias"
PROMPT = "<|im_start|>system\n私有\n<|im_end|>\n<|im_start|>assistant"
ADDRESS = client.probe.endpoint("http://[::1]:8000/v1")
DONE = b"data: [DONE]\n\n"


def events():
    base = dict(id="cmpl-id", object="text_completion", model=MODEL, created=10)
    return [
        dict(
            base, choices=[dict(index=0, text="private", token_ids=[22], prompt_token_ids=[10, 11])]
        ),
        dict(base, choices=[dict(index=0, text="", token_ids=[2], finish_reason="stop")]),
        dict(
            base,
            choices=[],
            usage=dict(
                prompt_tokens=2,
                completion_tokens=2,
                total_tokens=4,
                prompt_tokens_details=dict(cached_tokens=0),
            ),
        ),
    ]


def frames(rows):
    return [b"data: " + json.dumps(row).encode() + b"\r\n\r\n" for row in rows] + [DONE]


class Socket:
    def __init__(self, chunks, *, mime="text/event-stream", status=200):
        response = (
            f"HTTP/1.1 {status} Status\r\nContent-Type: {mime}; charset=utf-8\r\n"
            "Transfer-Encoding: chunked\r\n\r\n"
        ).encode()
        for data in chunks:
            response += b"%x\r\n" % len(data) + data + b"\r\n"
        self.payload = io.BytesIO(response + b"0\r\n\r\n")
        self.sent = bytearray()
        self.closed = False
        self.interrupted = threading.Event()

    def setsockopt(self, *args):
        pass

    def sendall(self, data):
        self.sent.extend(data)

    def makefile(self, mode):
        return self.payload

    def shutdown(self, how):
        self.interrupted.set()

    def close(self):
        self.closed = True


class Client(unittest.TestCase):
    def setUp(self):
        stub = patch.object(socket, "create_connection")
        self.connect = stub.start()
        self.addCleanup(stub.stop)
        self.stop = threading.Event()
        self.deadline = time.perf_counter_ns() + 5_000_000_000

    def send(self, chunks, cap=2, address=ADDRESS, *, stop_ids=None, **kwargs):
        self.connect.reset_mock()
        sock = self.connect.return_value = Socket(chunks, **kwargs)
        try:
            return client.request(
                address,
                MODEL,
                PROMPT,
                max_tokens=cap,
                deadline_ns=self.deadline,
                stop=self.stop,
                stop_ids=stop_ids,
            )
        finally:
            self.assertEqual(self.connect.call_count, 1)
            self.assertEqual(self.connect.call_args.args[0], address)
            self.assertTrue(sock.closed)

    def test_exact_input_body_ids_and_wire_digest_across_fragments(self):
        a, b, usage, done = frames(events())
        raw = [b": keepalive\n\n" + a[:11], a[11:], b, usage + done]
        start = time.perf_counter_ns()
        row = self.send(raw)
        self.assertTrue(start <= row["first_ns"] < row["last_ns"] <= time.perf_counter_ns())
        self.assertEqual(
            row,
            dict(
                input_tokens=2,
                input_ids_sha256=digest([10, 11]),
                tokens=2,
                answer_sha256=digest([22, 2]),
                finish="stop",
                cached_tokens=0,
                first_ns=row["first_ns"],
                last_ns=row["last_ns"],
                stream_sha256=hashlib.sha256(b"".join(raw)).hexdigest(),
            ),
        )
        headers, body = self.connect.return_value.sent.split(b"\r\n\r\n")
        self.assertTrue(headers.startswith(b"POST /v1/completions HTTP/1.1"))
        self.assertIn(b"Accept: text/event-stream", headers)
        self.assertEqual(
            json.loads(body),
            dict(
                model=MODEL,
                prompt=PROMPT,
                add_special_tokens=False,
                echo=False,
                n=1,
                seed=0,
                temperature=0,
                ignore_eos=False,
                max_tokens=2,
                return_token_ids=True,
                stream=True,
                stream_options={"include_usage": True},
            ),
        )

    def test_single_eos_metadata_and_separate_stop(self):
        a, b, usage = events()
        a["prompt_token_ids"] = a["choices"][0].pop("prompt_token_ids")
        a["choices"][0].update(text="one", token_ids=[2])
        b["choices"][0].update(token_ids=[], stop_reason=2)
        usage["usage"] = dict(prompt_tokens=2, completion_tokens=1, total_tokens=3)
        row = self.send(frames([a, b, usage]), cap=1, address=("127.0.0.1", 1))
        self.assertEqual(row["first_ns"], row["last_ns"])
        self.assertIsNone(row["cached_tokens"])
        self.assertEqual(row["answer_sha256"], digest([2]))

    def test_two_reviewed_stop_ids_bind_exact_request_and_final_token(self):
        for stops in ([3, 2], (3, 2)):
            for last in stops:
                rows = events()
                rows[1]["choices"][0]["token_ids"] = [last]
                result = self.send(frames(rows), stop_ids=stops)
                self.assertEqual(result["stop_id"], last)
                self.assertEqual(result["answer_sha256"], digest([22, last]))
                body = self.connect.return_value.sent.split(b"\r\n\r\n")[1]
                expected = json.loads(client.request_body(MODEL, PROMPT, 2))
                self.assertEqual(json.loads(body), dict(expected, stop_token_ids=[3, 2]))
                self.assertEqual(body, client.request_body(MODEL, PROMPT, 2, stop_ids=stops))

    def test_foreign_or_early_eos_fails_even_without_stop_reason(self):
        for first, last, reason in (
            (22, 4, None),
            (22, 4, 4),
            (3, 2, None),
            (2, 3, 3),
            (2, 2, None),
            (22, 3, 2),
        ):
            rows = events()
            rows[0]["choices"][0].update(token_ids=[first])
            rows[1]["choices"][0].update(token_ids=[last])
            if reason is not None:
                rows[1]["choices"][0]["stop_reason"] = reason
            with self.subTest(first=first, last=last, reason=reason), self.assertRaises(ValueError):
                self.send(frames(rows), stop_ids=[2, 3])

    def test_terminal_metadata_only_and_empty_output(self):
        a, b, u = events()
        a["choices"][0]["token_ids"] = [0]
        b["choices"][0].update(token_ids=[], stop_reason=0)
        u["usage"].update(completion_tokens=1, total_tokens=3)
        result = self.send(frames([a, b, u]), cap=1, stop_ids=(2, 0))
        self.assertEqual(result["stop_id"], 0)
        self.assertEqual(result["first_ns"], result["last_ns"])
        for stops in (None, (2, 0)):
            with self.assertRaises(ValueError):
                client._stream(enumerate(frames([b, u])), MODEL, 1, stop_ids=stops)

    def test_invalid_stops_rejected_before_connection(self):
        for bad in ([], (), {}, [1, 1], (2, False), [2.0], [-1], [2**31], "2", b"2", {2, 3}, 2):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                client.request_body(MODEL, PROMPT, 2, stop_ids=bad)
            with self.assertRaises(ValueError):
                client.request(
                    ADDRESS,
                    MODEL,
                    PROMPT,
                    max_tokens=2,
                    deadline_ns=self.deadline,
                    stop=self.stop,
                    stop_ids=bad,
                )
        self.connect.assert_not_called()

    def test_stop_ids_cannot_change_while_waiting_for_response(self):
        stops = [2, 3]

        def mutate(*args, **kwargs):
            stops[:] = [4]
            return self.connect.return_value

        self.connect.side_effect = mutate
        self.assertEqual(self.send(frames(events()), stop_ids=stops)["stop_id"], 2)
        self.assertEqual(stops, [4])

    def test_incomplete_or_buffered_events(self):
        a, b, u, d = frames(events())
        for raw in (
            [a + b, u, d],
            [a, b, d],
            [a, u, d],
            [a, b, u],
            [a, b, u, d, d],
            [a, b, u, d, a],
            [a, b, u, u, d],
            [a, b, a, u, d],
            [a, b, u, d[:-1]],
            [b"data: private\n\n"],
            [a.replace(b'"index": 0', b'"index":1,"index":0'), b, u, d],
        ):
            with self.assertRaises(ValueError):
                self.send(raw)
        with self.assertRaises(ValueError):
            self.send([a, b, u, d], cap=1)

    def test_identity_choice_token_and_usage_drift(self):
        for change in (
            lambda a, b, u: a["choices"][0].update(text=" "),
            lambda a, b, u: a.update(error="private"),
            lambda a, b, u: b.update(id="other"),
            lambda a, b, u: u.update(model="other"),
            lambda a, b, u: a.update(object="chat.completion"),
            lambda a, b, u: a["choices"].append(a["choices"][0]),
            lambda a, b, u: a["choices"][0].update(index=False),
            lambda a, b, u: a["choices"][0].pop("prompt_token_ids"),
            lambda a, b, u: b.update(prompt_token_ids=[10, 13]),
            lambda a, b, u: a["choices"][0].update(token_ids=[True]),
            lambda a, b, u: a["choices"][0].pop("token_ids"),
            lambda a, b, u: b["choices"][0].update(token_ids=[22, 2]),
            lambda a, b, u: b["choices"][0].update(finish_reason="length"),
            lambda a, b, u: b["choices"][0].update(stop_reason="text"),
            lambda a, b, u: u["usage"].update(total_tokens=5),
            lambda a, b, u: u["usage"].update(completion_tokens=1),
            lambda a, b, u: u["usage"].update(prompt_tokens=2.0),
            lambda a, b, u: u["usage"].update(prompt_tokens_details={"cached_tokens": 1}),
            lambda a, b, u: b.update(num_cached_tokens=False),
        ):
            rows = events()
            change(*rows)
            with self.assertRaises(ValueError):
                self.send(frames(rows))

    def test_no_aliases_proxies_or_retries_and_redacted_errors(self):
        for address in (("localhost", 80), ("0.0.0.0", 1), ("127.0.0.1", True), ("::1", 65536)):
            with self.assertRaises(ValueError):
                client.identity(address, MODEL, deadline_ns=self.deadline)
        self.connect.assert_not_called()
        for kw in (dict(status=307), dict(status=500), dict(mime="application/json")):
            with self.assertRaises(ValueError):
                self.send(frames(events()), **kw)
        self.connect.side_effect = OSError("private")
        with self.assertRaises(ValueError) as caught:
            client.identity(ADDRESS, MODEL, deadline_ns=self.deadline)
        self.assertNotIn("private", str(caught.exception))
        self.assertIsNone(caught.exception.__context__)

    def test_stable_model_identity_and_no_duplicate_alias(self):
        card = dict(id=MODEL, root="local", parent=None, max_model_len=4096)
        for cards in ([dict(card, created=1)], [dict(card, created=2)], [card, card], []):
            sock = self.connect.return_value = Socket(
                [json.dumps(dict(data=cards)).encode()], mime="application/json"
            )
            if len(cards) == 1:
                self.assertEqual(
                    client.identity(ADDRESS, MODEL, deadline_ns=self.deadline), digest(card)
                )
            else:
                with self.assertRaises(ValueError):
                    client.identity(ADDRESS, MODEL, deadline_ns=self.deadline)
            self.assertTrue(sock.sent.startswith(b"GET /v1/models "))
            self.assertTrue(sock.closed)

    def test_limits_and_pre_cancel(self):
        with patch.object(client, "LIMIT", 512), self.assertRaises(ValueError):
            self.send([b":" + b"x" * 512])
        self.stop.set()
        self.connect.reset_mock()
        with self.assertRaises(TimeoutError):
            client.request(
                ADDRESS, MODEL, PROMPT, max_tokens=2, deadline_ns=self.deadline, stop=self.stop
            )
        with self.assertRaises(TimeoutError):
            client.identity(ADDRESS, MODEL, deadline_ns=time.perf_counter_ns())
        self.connect.assert_not_called()

    def test_cancellation_interrupts_pending_read_and_closes(self):
        sock = self.connect.return_value = Socket(frames(events()))

        def blocked(_):
            self.stop.set()
            if not sock.interrupted.wait(1):
                raise AssertionError
            return b""

        sock.payload.read1 = blocked
        with self.assertRaises(TimeoutError):
            client.request(
                ADDRESS, MODEL, PROMPT, max_tokens=2, deadline_ns=self.deadline, stop=self.stop
            )
        self.assertTrue(sock.interrupted.is_set() and sock.closed)

    def test_deadline_interrupts_even_without_external_stop(self):
        sock = self.connect.return_value = Socket(frames(events()))
        waiting = threading.Event()

        def clock():
            return self.deadline if waiting.is_set() else self.deadline - 1_000_000_000

        def blocked(_):
            waiting.set()
            sock.interrupted.wait(1)
            return b""

        sock.payload.read1 = blocked
        with patch.object(client.time, "perf_counter_ns", clock), self.assertRaises(TimeoutError):
            client.request(
                ADDRESS, MODEL, PROMPT, max_tokens=2, deadline_ns=self.deadline, stop=self.stop
            )
        self.assertTrue(sock.interrupted.is_set() and sock.closed)
        self.assertFalse(self.stop.is_set())

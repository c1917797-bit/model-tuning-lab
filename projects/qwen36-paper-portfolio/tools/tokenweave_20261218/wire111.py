"""S111. Loopback-only test of 32 complete HTTP packets ready at release.

Run on the source host beside wire41.py and ingress41.py. Keep the S41
receiver, independent sockets, uncapped sends, two warmups, single 33-party
barrier and HTTP 422 checks. No trace input, model, scheduler or device.
"""
import json
import os
from pathlib import Path
import sys
import threading

import wire41 as w
from wire41 import pump, check


class EncodedLink(pump.Link):
    def wait(self, timeout=None):
        # This is the encoder's body-ready callback. Synchronize exactly once,
        # in ReadyWire.submit after http.client has constructed the headers.
        check(not hasattr(self, "body"), "duplicate body")
        self.body = self.folder.read_bytes()
        self.timeout = timeout
        self.meta.update(body_bytes=len(self.body), request_sha256=pump.fc.sha(self.body),
                         body_ready_ns=pump.now())


class ReadyWire(pump.Wire):
    def __init__(self, original):
        super().__init__(original)
        self.links = {k: EncodedLink(self, k) for k in pump.KEYS}

    def submit(self, link, packet):
        check(link.packet is None and not hasattr(link, "staged") and
              "claimed_ns" in link.meta, "premature or duplicate staging")
        link.staged = memoryview(packet)
        link.meta.update(encoder_claimed_ns=link.meta.pop("claimed_ns"), encoded_ns=pump.now())
        self.gate.wait(link.timeout)
        with self.lock:
            if self.thread is None:
                # The first released worker hands all ready packets to ONE pump.
                # No per-request connect, sent or response wait in this handoff.
                wake = pump.now()
                check(len(self.links) == 32 and all(hasattr(x, "staged") and x.sock is None
                      and x.packet is None for x in self.links.values()), "incomplete release")
                submitted = pump.now()
                for x in self.links.values():
                    x.meta.update(wake_ns=wake, dispatch_ns=submitted, claimed_ns=pump.now())
                    x.packet = x.staged
                    x.meta["posted_ns"] = pump.now()
                self.thread = threading.Thread(target=self._pump, name="http111")
                self.thread.start()
        check(link.sent.wait(self.deadline.remaining()), "write timeout")
        if self.error is not None:
            raise RuntimeError("network pump failed") from self.error
        return link.sock

    def request_case(self, base, key, alias, body, out, deadline, barrier=None):
        if barrier is None:
            return super().request_case(base, key, alias, body, out, deadline)
        # Retain the unmodified encoder receipt. Its submit clock marks the
        # start of HTTP encoding before release, not the batch dispatch.
        staging = out/"encoding"
        staging.mkdir(exist_ok=True)
        result = super().request_case(base, key, alias, body, staging, deadline, barrier)
        source = staging/key
        raw = w.read(source/"receipt.json")
        meta = self.links[key].meta
        check(raw["key"] == key and raw["http_status"] == 422 and raw["error"] and
              not raw["output_token_ids"] and raw["request_sha256"] == meta["request_sha256"]
              and meta["body_ready_ns"] <= raw["submit_ns"] <= meta["encoder_claimed_ns"]
              <= meta["encoded_ns"] <= meta["wake_ns"] <= meta["dispatch_ns"]
              <= meta["claimed_ns"] <= meta["posted_ns"], "encoder or dispatch receipt")
        # A separate transport receipt goes through wire41.audit unchanged.
        # Both timestamps come from events, neither is inferred from release.
        folder = out/key
        folder.mkdir()
        (folder/"request.json").write_bytes((source/"request.json").read_bytes())
        receipt = dict(key=key, submit_ns=meta["dispatch_ns"], encoder_submit_ns=raw["submit_ns"],
                       http_status=raw["http_status"], error=raw["error"],
                       request_sha256=raw["request_sha256"], output_token_ids=raw["output_token_ids"])
        with (folder/"receipt.json").open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle)
        return result

    def trace(self):
        rows = super().trace()
        check(len({x["dispatch_ns"] for x in rows}) == 1 and
              max(x["posted_ns"] for x in rows) <= min(x["connect_ns"] for x in rows),
              "not a single ready batch")
        return rows


def run(c, cycles=8):
    check(c.length == 65536 and cycles >= 2 and cycles % 2 == 0, "Q64 balanced cycles")
    base = pump.Wire
    arms = {"S41": base, "ready": ReadyWire}
    series = {k: [] for k in arms}
    try:
        for i in range(cycles):
            for name in (("ready", "S41") if i % 2 else ("S41", "ready")):
                pump.Wire = arms[name]
                series[name].append(w.burst(c, True))
    finally:
        pump.Wire = base
    orders = {k: pump.dispersion(s) for k, s in series.items()}
    return dict(order_only=True, synthetic_http_422=cycles*2*34, workload_body_match=True,
                simultaneous=True, independent_connections=32, pairs_are_independent=False,
                receiver="S41 loopback full-body reads", release="one barrier after HTTP packet assembly",
                server_inference=False, worker_observed=False, formal=False, throughput_claim=False,
                length=c.length, order=orders)


def main():
    try:
        check(len(sys.argv) == 2, "one evidence root")
        os.umask(0o077)
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
        check(w.digest(Path(w.__file__)) == "6f366094ee4d3ac3784c32791d82f559a46baaaeaa16284f0ff89a5ae074926f",
              "wrong wire41 reader")
        c = w.prepare(Path(sys.argv[1]).resolve(strict=True), 65536)
        print(json.dumps(run(c), sort_keys=True, allow_nan=False))
        return 0
    except Exception as exc:
        trace = exc.__traceback__
        while trace.tb_next:
            trace = trace.tb_next
        print(json.dumps(dict(status="incomplete_evidence", formal=False, error=type(exc).__name__,
                              line=trace.tb_lineno, source=Path(trace.tb_frame.f_code.co_filename).name)))
        return 3


if __name__ == "__main__":
    raise SystemExit(main())

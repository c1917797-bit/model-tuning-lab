"""Derive the idle-loop repair from the exact standalone rc3 intake module."""
from hashlib import sha256


SOURCE = "15585d0017599f6d90cab949ecedf4d2c88f81bd6b5bcb3d67912ee9cdf8f455"


def derive(source: bytes) -> bytes:
    if type(source) is not bytes or sha256(source).hexdigest() != SOURCE:
        raise ValueError("unexpected rc3 intake source")
    start = b"    def intake(self):\n"
    markers = b"        if state.activated and not state.announced"
    end = b"        self._notify_idle_state_callbacks()\n"
    resume = b"        pair, state.short.last_pair = state.short.last_pair, None\n"
    bounds = (start, markers, end, resume)
    if any(source.count(s) != 1 for s in bounds):
        raise ValueError("ambiguous intake boundary")
    a, b, c, d = (source.index(s) for s in bounds)
    if not a < b < c < d:
        raise ValueError("invalid intake order")
    notices = b"".join(b"    " + line for line in source[b:c].splitlines(keepends=True))
    before = b'''    def intake(self):
        if (type(self) is not cls or not self.process_input_queue_block
                or not self.is_running() or self.has_work()):
            return drain(self)
        state = getattr(self, "_weave_intake", None)
        if state is not None and not state.enabled(self):
            return drain(self)
        inbox = self.input_queue
        if state is not None:
'''
    loop = b'''        # Mirror the stock idle loop. A control may leave the engine idle.
        # A first ADD always ends this loop, even if it is the only message.
        while self.process_input_queue_block and self.is_running() and not self.has_work():
            self._notify_idle_state_callbacks()
            if inbox.empty():
                with self.aborts_queue.mutex:
                    self.aborts_queue.queue.clear()
            item = inbox.get(block=True)
            # The receiver may register while the original idle get blocks.
            state = getattr(self, "_weave_intake", None)
            if state is not None:
                state.seen = state.solo = state.cold = False
                state.short.last_pair = None
            self._handle_client_request(*item)
            if item[0] == add:
                if (state is None or state is not getattr(self, "_weave_intake", None)
                        or not state.enabled(self)):
                    return drain(self)
                break
            if (not self.aborts_queue.empty()
                    or str(getattr(item[0], "name", item[0])).upper() == "ABORT"):
                return drain(self)
        else:
            return drain(self)
'''
    return source[:a] + before + notices + loop + source[d:]

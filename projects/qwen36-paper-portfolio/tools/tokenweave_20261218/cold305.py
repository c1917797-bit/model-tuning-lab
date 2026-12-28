"""Derive the isolated cold-prefix candidate from the archived rc2 module."""
from hashlib import sha256


SOURCE = "3f87d0db0cf944e201b519e879973c61620c1730492e134544c155f92b1e13bb"


_NEIGHBOR = b'''def _cold_neighbor(inbox, add, item, pair, block):
    """Look only at the ready FIFO head. Never consume a second message."""
    if pair is None:
        return False
    try:
        client = item[1][0].client_index
        if type(client) is not int or client < 0:
            return False
        with inbox.mutex:
            if not inbox.queue or inbox.queue[0][0] != add:
                return False
            head = inbox.queue[0]
        # Only the consumer removes messages. Producers may append controls
        # during this comparison, so recheck the complete queue before use.
        other = head[1][0]
        peer = other.client_index
        if type(peer) is not int or peer != client:
            return False
        key = _short_key(other, block)
        if key is None or pair[0] != key[0] or pair[1] == key[1]:
            return False
        with inbox.mutex:
            return bool(inbox.queue and inbox.queue[0] is head
                        and all(message[0] == add for message in inbox.queue))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return False


'''


def derive(source: bytes) -> bytes:
    """Pure source transformation. Only an unmodified rc2 input is accepted."""
    if type(source) is not bytes or sha256(source).hexdigest() != SOURCE:
        raise ValueError("unexpected rc2 intake source")
    changes = (
        (b"class _SharedPrefixes:\n", _NEIGHBOR + b"class _SharedPrefixes:\n"),
        (b"    def observe(self, req, block):\n",
         b"    def observe(self, req, block):\n"
         b"        self.last_pair = None\n"),
        (b"        prefix, tail = pair\n",
         b"        self.last_pair = pair\n"
         b"        prefix, tail = pair\n"),
        (b"        self.short = _SharedPrefixes()\n",
         b"        self.short = _SharedPrefixes()\n"
         b"        self.cold = self.cold_activated = self.cold_announced = False\n"),
        (b"        # Mirror the pinned idle get. Only a hot, uncontended first ADD can\n",
         b"        # Mirror the pinned idle get. Only a shared, uncontended first ADD can\n"),
        (b"        self._notify_idle_state_callbacks()\n",
         b"        if state.cold_activated and not state.cold_announced and inbox.empty():\n"
         b"            state.cold_announced = True\n"
         b'            print(f"q38_weave cold active pid={os.getpid()}", flush=True)\n'
         b"        self._notify_idle_state_callbacks()\n"),
        (b"        state.seen = state.solo = False\n",
         b"        state.seen = state.solo = state.cold = False\n"
         b"        state.short.last_pair = None\n"),
        (b"        if (item[0] != add or not state.seen or not self.is_running() or not self.has_work()\n",
         b"        pair, state.short.last_pair = state.short.last_pair, None\n"
         b"        if (item[0] != add or (not state.seen and pair is None)\n"
         b"                or not self.is_running() or not self.has_work()\n"),
        (b"        with inbox.mutex:\n"
         b"            control = any(message[0] != add for message in inbox.queue)\n"
         b"        if control or not self.aborts_queue.empty():\n",
         b"        if state.seen:\n"
         b"            with inbox.mutex:\n"
         b"                control = any(message[0] != add for message in inbox.queue)\n"
         b"            if control:\n"
         b"                return drain(self)\n"
         b"        elif not _cold_neighbor(inbox, add, item, pair, state.block):\n"
         b"            return drain(self)\n"
         b"        if not self.aborts_queue.empty():\n"),
        (b"        state.solo = True\n",
         b"        state.cold = not state.seen\n"
         b"        state.solo = True\n"),
        (b"                if state.short_seen:\n",
         b"                if state.cold:\n"
         b"                    state.cold_activated = True\n"
         b"                elif state.short_seen:\n"),
    )
    result = source
    for anchor, replacement in changes:
        if result.count(anchor) != 1:
            raise ValueError("ambiguous intake boundary")
        result = result.replace(anchor, replacement)
    return result

"""Derive a standalone intake module from the exact S297 source bytes."""
from hashlib import sha256


SOURCE = "7019a7dcf862da6549da67f11ca4f9247b83857cb65948aea60dc985073d3fc8"


_SHORT = b'''def _short_key(req, block):
    """Only unsalted text with a complete quarter block and a nonempty tail."""
    n = getattr(req, "num_prompt_tokens", None)
    if (type(block) is not int or block < 4 or block % 4 or type(n) is not int
            or not block // 4 < n < block or getattr(req, "resumable", False)
            or getattr(req, "cache_salt", None) is not None
            or getattr(req, "lora_request", None) is not None
            or getattr(req, "prompt_embeds", None) is not None
            or getattr(req, "encoder_prompt_token_ids", None) is not None):
        return None
    for field in ("mm_features", "multi_modal_data", "multi_modal_inputs", "mm_hashes"):
        value = getattr(req, field, None)
        if value is not None and (not isinstance(value, (tuple, list, dict)) or len(value)):
            return None
    ids = getattr(req, "prompt_token_ids", None)
    if not isinstance(ids, (list, tuple)) or len(ids) != n:
        return None
    edge = block // 4
    return sha256(array("I", ids[:edge])).digest(), sha256(array("I", ids[edge:])).digest()


class _SharedPrefixes:
    """Keep 256 distinct short prefixes, separate from the full-block LRU."""
    def __init__(self):
        self.recent = OrderedDict()

    def observe(self, req, block):
        try:
            pair = _short_key(req, block)
        except (TypeError, ValueError, OverflowError, IndexError):
            return False
        if pair is None:
            return False
        prefix, tail = pair
        # A first digest remembers a single distinct tail. None means at
        # least two tails were already seen. Test before including this ADD.
        first = self.recent.pop(prefix, tail)
        self.recent[prefix] = first if first == tail else None
        if len(self.recent) > 256:
            self.recent.popitem(last=False)
        return first is None


'''


def derive(source: bytes) -> bytes:
    """Return UTF-8 module bytes. Reject source drift and double application."""
    if type(source) is not bytes or sha256(source).hexdigest() != SOURCE:
        raise ValueError("unexpected intake source")
    changes = (
        (b"        self.recent = OrderedDict()\n",
         b"        self.recent = OrderedDict()\n"
         b"        self.short = _SharedPrefixes()\n"
         b"        self.short_seen = self.short_activated = self.short_announced = False\n"),
        (b"class _Intake:\n", _SHORT + b"class _Intake:\n"),
        (b"    def remember(self, req):\n",
         b"    def remember(self, req):\n"
         b"        self.short_seen = self.short.observe(req, self.block)\n"
         b"        if self.short_seen:\n"
         b"            self.seen = True\n"
         b"            return\n"),
        (b"        self._notify_idle_state_callbacks()\n",
         b"        if state.short_activated and not state.short_announced and inbox.empty():\n"
         b"            state.short_announced = True\n"
         b'            print(f"q38_weave subblock active pid={os.getpid()}", flush=True)\n'
         b"        self._notify_idle_state_callbacks()\n"),
        (b"                state.activated = True\n",
         b"                if state.short_seen:\n"
         b"                    state.short_activated = True\n"
         b"                else:\n"
         b"                    state.activated = True\n"),
    )
    result = source
    for anchor, replacement in changes:
        if result.count(anchor) != 1:
            raise ValueError("ambiguous intake boundary")
        result = result.replace(anchor, replacement)
    return result

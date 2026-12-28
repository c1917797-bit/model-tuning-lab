"""Close the cold queue handoff race in a separate experimental plugin."""
from hashlib import sha256
from pathlib import Path
import tempfile
from unittest.mock import patch

import build297 as build


PARENT = "972e4fddae97596b31680c0883bbe46bad4d4f36f617dcd7bd4c4f226059d823"
VERSION = "0.2.2rc7"
STEM = "q38_weave-" + VERSION
WHEEL = STEM + "-py3-none-any.whl"
DIST = STEM + ".dist-info"
PAYLOAD = build.NAMES | {DIST+"/"+f for f in ("entry_points.txt", "METADATA")}
BASE = build.PROJECT/"candidates/0.2.2rc4"


def derive(source):
    if type(source) is not bytes or sha256(source).hexdigest() != PARENT:
        raise ValueError("unexpected rc4 intake")
    text = source.decode("utf-8")
    old = """            if not inbox.queue or inbox.queue[0][0] != add:
                return False"""
    new = """            if not inbox.queue:
                return None  # No head yet. Distinct from a rejected head.
            if inbox.queue[0][0] != add:
                return False"""
    if text.count(old) != 1:
        raise ValueError("head check")
    text = text.replace(old, new)
    start = text.index("        if state.seen:\n", text.index("    def intake(self):"))
    end = text.index("        state.cold = not state.seen", start)
    return text[:start] + """        if not state.seen:
            match = _cold_neighbor(inbox, add, item, pair, state.block)
            if match is None:
                # The stock drain checks for emptiness before accepting more
                # work. Finish at that observation, or classify a newly ready
                # head exactly once. No spin, waiting or additional dequeue.
                if not self.aborts_queue.empty():
                    return drain(self)
                if inbox.empty():
                    return
                match = _cold_neighbor(inbox, add, item, pair, state.block)
            if not match:
                return drain(self)
        # Recheck both control channels after inspecting the peer. Neither
        # queue lock is held during hashing, handling, or native draining.
        if not self.aborts_queue.empty():
            return drain(self)
        with inbox.mutex:
            control = any(message[0] != add for message in inbox.queue)
        if control:
            return drain(self)
""" + text[end:]


def render():
    return derive((BASE/"src/q38_weave/intake.py").read_bytes())


def configure(folder):
    return patch.multiple(build, HERE=folder, VERSION=VERSION, STEM=STEM,
                          WHEEL=WHEEL, DIST=DIST, PAYLOAD=PAYLOAD)


def make(dest):
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        extra = folder/"intake297.py"
        extra.write_bytes(render().encode())
        with configure(folder):
            raw = build.sources(build.PROJECT, extra)
            for path, data in raw.items():
                if path.endswith("/intake.py"):
                    continue
                parent = (BASE/"src"/path).read_bytes()
                if path.endswith("/__init__.py"):
                    parent = parent.replace(b"0.2.2rc4", VERSION.encode())
                build.need(parent == data, "non-intake change: " + path)
            build.build(dest)


if __name__ == "__main__":
    import sys
    make(Path(sys.argv[1]).resolve())

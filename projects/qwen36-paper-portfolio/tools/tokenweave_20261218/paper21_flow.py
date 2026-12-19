"""Apply shared-weight GEMM fusion to the pinned ALT deployment."""
from hashlib import sha256

INPUT_SHA = "730ca8814778d49559b49aa0f9d44a2c937a8df12f43168debf6e693a6a81fbb"

BEFORE = '''        for i, select in enumerate(selectors):
            h = acquire(i)
            mark(f"q.{i}.start")
            q = linear(h["value"], d["wq"])
            mark(f"q.{i}.end")
            h["q"] = q
            del q
        # Allocate the returned tensors only after both projection pieces
        # have consumed their inputs. Release one complete field at a time.
        for key, name in (("norm2", "value"), ("q", "q"), ("res2", "residual")):
'''
AFTER = '''        # Keep the second communication wait in the timed region. The
        # full next projection now needs both normalized halves at once.
        for i in range(2):
            acquire(i)
        for key, name in (("norm2", "value"), ("res2", "residual")):
'''


def render(source: bytes) -> bytes:
    if type(source) is not bytes or sha256(source).hexdigest() != INPUT_SHA:
        raise ValueError("unapproved ALT deployment")
    text = source.decode("utf-8")
    for old, new in (
            (BEFORE, AFTER),
            ('            if key != "q":\n                release_on_origin()',
             '            release_on_origin()'),
            ('    except Exception:\n',
             '        mark("q.full.start")\n'
             '        out["q"] = linear(out["norm2"], d["wq"])\n'
             '        mark("q.full.end")\n'
             '    except Exception:\n')):
        if text.count(old) != 1:
            raise ValueError("ambiguous fusion anchor")
        text = text.replace(old, new)
    result = text.encode("utf-8")
    compile(result, "<tw_lean.paper21>", "exec")
    return result

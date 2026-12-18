"""Synthetic coverage controls for free-order audits. No model or NPU is used."""
from hashlib import sha256
import unittest

from audit_integrity import validate


EXPECTED_ANCHORS = (0, 4096, 8128, 8192, 12288, 16320, 16384, 20480, 24512, 24576, 28672, 32704)


def digest(value):
    return sha256(repr(value).encode()).hexdigest()


def fixture(start=16384, lengths=(16384,), tokens=8):
    obj = dict(q=30, rid="target", ids=list(range(tokens)), parts={}, geometry=[], steps=[],
               top={i: (digest(i), [], []) for i in range(1, min(5, tokens)+1)}, _core_events=[])
    for n in lengths:
        batch = [(55, 0, 32770, 1), (30, 1, start, n), (13, 2, 0, 1024)]
        obj["steps"].append((start+n-32768+1, batch, 1))
        obj["geometry"].append([start, n, 1, n+1025, None])
        for rank in range(4):
            for layer in (0, 1, 2, 4):
                parts = {}
                for part in ("qkv", "b", "a", "core"):
                    parts[part] = {}
                    for k in EXPECTED_ANCHORS:
                        if start <= k and k+64 <= start+n:
                            key = (layer, part, k, rank)
                            parts[part][str(k)] = obj["parts"][key] = digest((key, start))
                obj["_core_events"].append(dict(id="target", rank=rank, layer=layer,
                    start=start, n=n, offset=1, width=n+1025, parts=parts))
        start += n
    for i in range(2, tokens+1):
        obj["steps"].append((i, [(30, 0, 32768+i-2, 1)], 0))
    return obj


def check(obj, phase="first", arm="B"):
    validate({phase+"-30": obj}, {"arm": arm})


class Integrity(unittest.TestCase):
    def test_different_runs_and_short_answer(self):
        check(fixture(tokens=2))
        check(fixture(0, (16384, 16384)), "split", "A")
        check(fixture(0, (16384, 8190, 8194)), "native")
        check(fixture(0, (32768,)), "control")
        check(fixture(0, (16384, 16384)), "cold")
        check(fixture(lengths=(8192, 8192)), "second")

    def test_crossed_window_is_not_expected(self):
        o = fixture(lengths=(8190, 8194))
        key = (1, "b", 24512, 0)
        self.assertNotIn(key, o["parts"])
        check(o)
        o["parts"][key] = digest(0)
        with self.assertRaisesRegex(ValueError, "GDN coverage"):
            check(o)

    def test_missing_core_or_rank(self):
        for key in (None, (4, "core", 32704, 3), (0, "qkv", 16384, 0)):
            o = fixture()
            del o["_core_events"]
            if key is None:
                o["parts"].clear()
            else:
                del o["parts"][key]
            with self.assertRaisesRegex(ValueError, "GDN coverage"):
                check(o)

    def test_extra_anchor_rank_or_layer(self):
        for key in ((3, "a", 16384, 0), (0, "a", 16512, 1), (4, "core", 32704, 4)):
            o = fixture()
            o["parts"][key] = digest(key)
            with self.assertRaisesRegex(ValueError, "GDN coverage"):
                check(o)

    def test_event_geometry_and_ownership(self):
        for field in ("offset", "id", "n", "width", "rank"):
            o = fixture()
            o["_core_events"][-1][field] = -1
            with self.assertRaises(ValueError):
                check(o)
        o = fixture(lengths=(8192, 8192))
        other = o["_core_events"][-1]["parts"]
        other["qkv"]["16384"] = o["_core_events"][15]["parts"]["qkv"]["16384"]
        with self.assertRaisesRegex(ValueError, "misplaced"):
            check(o)

    def test_gap_and_geometry(self):
        with self.assertRaisesRegex(ValueError, "incomplete prefill"):
            check(fixture(lengths=(8192,)))
        o = fixture()
        o["geometry"][0][2] = 2
        with self.assertRaisesRegex(ValueError, "geometry mismatch"):
            check(o)

    def test_logits_positions_and_digest(self):
        o = fixture()
        o["top"][6] = o["top"].pop(1)
        with self.assertRaisesRegex(ValueError, "positions"):
            check(o)
        o = fixture()
        o["top"][2] = ("z"*64, [], [])
        with self.assertRaisesRegex(ValueError, "digest"):
            check(o)

    def test_non_target_logits_also_checked(self):
        other = dict(q=55, ids=[77], top={2: (digest(8), [], [])}, parts={}, geometry=[])
        with self.assertRaisesRegex(ValueError, "positions"):
            validate({"first-30": fixture(), "first-55": other}, {"arm": "B"})

    def test_gdn_digest_and_values_independent(self):
        o = fixture()
        del o["_core_events"]
        k = (4, "core", 32704, 3)
        o["parts"][k] = digest("different from all other ranks")
        check(o)
        o["parts"][k] = "!"*64
        with self.assertRaisesRegex(ValueError, "digest"):
            check(o)


if __name__ == "__main__":
    unittest.main()

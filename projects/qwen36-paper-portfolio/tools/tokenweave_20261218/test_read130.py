"""CPU-only tests for the free HTTP readback. Fixtures contain no model data."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import free_compare as fc
import read130 as r


def fixture():
    rows = {k: [7234567]*512 for k in r.KEYS}
    ids = {s: deepcopy(rows) for s in (*r.HISTORY, "B")}
    for label, n in (("V26", 9), ("M26", 10), ("V58", 13)):
        for key in r.MEASURED[:n]:
            ids[label][key][279] += 1
    return ids


def frames():
    def block(n):
        while n:
            c = min(n, 8064)
            yield (1, c, 0, 0)
            n -= c
        yield (0, 0, 1, 2)
    return [(i, *row) for i, row in enumerate(
        [*block(32768), *block(16640), *block(532480)], 1)]


class ReadTests(unittest.TestCase):
    def test_equal_output_is_not_admission(self):
        ids = fixture()
        doc = r.compare(ids)
        self.assertEqual(doc["http_exit_expected"], 0)
        self.assertFalse(doc["numerical_gate_passed"] or doc["formal"] or doc["performance_credit"])
        self.assertTrue(doc["original_http_failures_retained"])
        self.assertEqual(doc["native_support_diagnostic_only"]["free"]["denominator"], 0)
        ids["B"][r.KEYS[0]][511] += 3
        self.assertEqual(r.compare(ids)["http_exit_expected"], 2)

    def test_earlier_branch_at_506_and_prefix_through_split(self):
        ids = fixture()
        key = r.old.KEY
        ids["B"][key][505] += 1
        ids["A27"][key][505] += 1
        ids["A27"][key][510] += 1
        ids["A2"][key][505] += 1
        ids["A2"][key][18] += 1
        ids["native28_C"][key][505] += 1
        ids["B"]["request-01"][505] += 1
        for i, pos in enumerate((1, 256, 257, 495, 512)):
            ids["B"][r.MEASURED[i]][pos-1] += 1
        doc = r.compare(ids)
        x = doc["vs_B"]["A"]
        self.assertEqual((x["measured_exact"], x["first_1"], x["early_1_256"],
                          x["late_257_512"], x["tail_495_512"]), (26, 1, 2, 4, 3))
        self.assertEqual((x["request20_first"], x["first_506"], x["unequal_at_506"]), (506, 1, 2))
        alt = doc["alternatives_among_A_disagreements"]
        self.assertEqual(alt["A2"]["same_prefix_and_first_alternative"], 0)
        self.assertEqual(alt["A27"]["same_prefix_and_first_alternative"], 1)
        support = doc["native_support_diagnostic_only"]
        self.assertEqual(support["free"]["identical_512"], 0)
        self.assertEqual(support["ordered"]["identical_512"], 1)
        self.assertEqual(support["any"]["same_prefix_and_first_alternative"], 1)
        self.assertNotIn("723456", json.dumps(doc))
        self.assertNotIn("sha256", json.dumps(doc))
        self.assertEqual(doc["http_exit_expected"], 2)

    def test_missing_and_historical_drift(self):
        ids = fixture()
        ids["V58"] = ids["A"]
        with self.assertRaisesRegex(ValueError, "historical"):
            r.compare(ids)
        ids["B"].pop(r.old.KEY)
        with self.assertRaisesRegex(ValueError, "membership"):
            r.compare(ids)
        ids = fixture()
        ids["B"][r.old.KEY].pop()
        with self.assertRaisesRegex(ValueError, "membership"):
            r.compare(ids)

    def test_contiguous_geometry_and_unsupported_inference(self):
        raw = frames()
        x = r.timeline(raw)
        self.assertEqual(sum(f[1] for f in x), 532480)
        self.assertEqual(r.engine(x, x)["status"], "no_difference_in_common_prefix")
        y = x.copy()
        y[1] = (2, 8064, 0, 0)
        self.assertEqual(r.engine(x, y)["first_step"], 2)
        self.assertIsNone(r.engine(x, x[:-1])["first_step"])
        for bad in (raw[:-1], raw[1:], raw[:5]+raw[6:], raw[:2]+raw[1:]):
            self.assertIsNone(r.timeline(bad))
            self.assertEqual(r.engine(x, r.timeline(bad))["status"], "insufficient_contiguous_geometry")
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"server.stdout").write_text("".join(
                "Iteration(%d): %d context requests, %d context tokens, %d generation requests, "
                "%d generation tokens, iteration elapsed time: 0.1\n" % row for row in raw))
            self.assertIsNone(r.geometry(fc, d))
            (d/"server.stderr").write_text("")
            self.assertEqual(r.geometry(fc, d), x)

    def test_owner_identity_and_inventory(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            d, b = root/"D", root/"tw130-v1.a2b3c4D5"
            d.mkdir()
            b.mkdir()
            (b/"exit_code").write_bytes(b"0\n")
            listing = (sha256(b"0\n").hexdigest()+"  ./exit_code\n").encode()
            pin = sha256(listing).hexdigest()
            r.seal(d, b, pin)
            self.assertEqual(r.old.inventory(b), pin)
            for invalid in (root/"tw130-v2.a2b3c4D5", d/b.name):
                with self.assertRaises(ValueError):
                    r.seal(d, invalid, pin)
            with self.assertRaises(ValueError):
                r.seal(d, b, "a"*63)
            (b/"other").write_bytes(b"extra")
            with self.assertRaisesRegex(ValueError, "inventory"):
                r.old.streams(fc, b/"candidate", pin)

    def test_same_transport_only(self):
        def write(p, data):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(data))
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            a, b, ref = d/"aaa/native", d/"bbb/candidate", d/"ccc/candidate"
            spec = dict(plugins=[dict(key="q38_weave", module="tw_live", files=["tw_live.py"],
                                      env={"Q38_WEAVE_MODE": "verify"})])
            extra = dict(VLLM_PLUGINS=fc.BASE+",q38_weave", PYTHONPATH=str(b/"site"),
                         Q38_WEAVE_MODE="verify", Q38_WEAVE_DIR=str(b/"q38_weave"))
            doc = dict(arm="B", baseline=a.parent.name, launcher_sha=r.LAUNCHER,
                       port=123, argv=["--port", "123"], pins={}, base_env_sha="env",
                       simultaneous=True, formal_comparison=False, spec=spec, plugin_env=extra)
            for folder, payload in ((b, b"B"), (ref, b"V")):
                (folder/"site").mkdir(parents=True)
                (folder/"site/tw_live.py").write_bytes(payload)
                write(folder/"ENTRY_PLAN.json", dict(doc, plugin_hashes={"tw_live.py": sha256(payload).hexdigest()}))
            write(a/"ENTRY_PLAN.json", {})
            for root in (a, b):
                write(root/"pid.json", {"pid": 1})
                write(root/"cleanup.json", dict(pid=1, server_exit=0))
                write(root/"client/CLIENT_RESULT.json", dict(concurrency=32, release_ns=4))
                for i, k in enumerate(r.KEYS):
                    write(root/"client"/k/"receipt.json",
                          dict(response_id=str(i), done_ns=2*i+2, submit_ns=min(4, 2*i),
                               usage=[dict(prompt_tokens_details={"cached_tokens": 16128 if i else 0})]))
            def render(blob, *, receipt):
                return b"B" if receipt else b"measure"
            with patch.object(fc, "identity", return_value=(32768, ["--port","PORT"], {}, "env")), \
                    patch.object(r.ragged130, "render", side_effect=render):
                self.assertTrue(r.protocol(fc, a, b, ref))
                plan = fc.read(b/"ENTRY_PLAN.json")
                for change in (dict(ordered_sha="ordered"), dict(simultaneous=False), dict(pins={"x": 1}),
                               dict(baseline="other"), dict(launcher_sha="untrusted")):
                    write(b/"ENTRY_PLAN.json", dict(plan, **change))
                    with self.assertRaisesRegex(ValueError, "original barrier"):
                        r.protocol(fc, a, b, ref)
                write(b/"ENTRY_PLAN.json", plan)
                (b/"site/tw_live.py").write_bytes(b"replacement")
                with self.assertRaisesRegex(ValueError, "receipt"):
                    r.protocol(fc, a, b, ref)


if __name__ == "__main__":
    unittest.main()

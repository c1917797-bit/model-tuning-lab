"""Synthetic CPU fixtures. No performance credit or device data."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cycle71_read as c
import joint70 as j


def pin(data):
    return sha256(data).hexdigest()


def put(p, value):
    body = value if isinstance(value, bytes) else json.dumps(value).encode()
    p.write_bytes(body)
    return pin(body)


def events(factor=1):
    e = {}

    def add(key, a, b):
        e[key+".start"], e[key+".end"] = a, b

    t = 0.
    for i in range(2, 6):
        p = str(i)+"/"
        e[p+"begin"] = t
        for k in range(9):
            if k >= 3:
                add(p+"wait."+str(k-3), t, t+.05)
                t += .05
            key = p+("o", "mlp", "q")[k//3]+"."+str(k % 3)
            add(key, t, t+1)
            if k == 3:
                add(p+"gate", t, t+.5)
            t += 1
            if k < 6:
                add(p+f"ar{1+k//3}.{k%3}", t, t+.4)
        add(p+"merge_norm", t, t+.2)
        add(p+"merge_q", t+.2, t+.4)
        t += .4
        e[p+"end"] = t
        if i == 2:
            add("attention", t, t+2)
            add("fia", t+.2, t+1.6)
            t += 2
        else:
            add(p+"ba", t, t+.5)
            add(p+"gdn", t+.5, t+3)
            add(p+"fla", t+.6, t+1.7)
            add(p+"vtc", t+1.8, t+2)
            t += 3
    e["done"] = t
    e["attention7.start"] = t+2
    return {k: v*factor for k, v in e.items()}


class Clock(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)/"D"
        self.root = root = self.d.parent/"current"/"Bobs"
        for name in ("site", "q38_observe", "q38_overlap29", "q38_resident38"):
            (root/name).mkdir(parents=True)
        put(root.parent/"exit_code", b"0\n")
        self.site = site = {k: put(root/"site"/k, k.encode()) for k in
                            ("tw_observe.py", "tw_lean.py", "tw_live.py", "vtc22.py")}
        self.focus = [{"position": i} for i in range(1, 49)]
        layout = [[[pin(b"a"), 0, 7168, 0], [pin(b"b"), 65540, 2, 1]],
                  [[pin(b"b"), 65542, 2, 1]],
                  [[pin(b"b"), 65544, 2, 1], [pin(b"a"), 7168, 7520, 0]]]
        self.arm = dict(layout=layout, summary=dict(
            eligible_steps=2, trace_sha256={}, owner="current", resident=[],
            plan_sha256=put(root/"ENTRY_PLAN.json", dict(plugin_hashes=site)),
            focus=dict(key="request-13", positions=48,
                       digest=pin(json.dumps(self.focus, sort_keys=True).encode()))))
        self.files = []
        for r in range(4):
            info = dict(rank=r, physical=r+2, pid=111+r)
            header = dict(info, logical=r, source=site["tw_observe.py"], length=c.Q64)
            lines = [header]
            frames = []
            for n, rows in enumerate(layout, 1):
                results = [[1, None, pin(b"y"), pin(b"z"), pin(b"d") if v[3] else None]
                           for v in rows] if r == 0 else None
                lines.append(dict(step=n, rank=r, rows=rows, results=results))
                if n != 2:
                    coords = [v[1:3] for v in rows]
                    frames.append(dict(index=len(frames)+1, projections=63,
                                       layout=pin(json.dumps(coords, separators=(",", ":")).encode()),
                                       n=sum(v[2] for v in rows),
                                       ms=events(1+(r if n == 1 else 3-r)*.05)))
            sm = root/"q38_observe"/f"sample-{r}.jsonl"
            self.arm["summary"]["trace_sha256"][sm.name] = put(
                sm, b"\n".join(json.dumps(row).encode() for row in lines)+b"\n")
            resident = root/"q38_resident38"/f"rank-{r}.json"
            self.arm["summary"]["resident"].append(dict(info, sha256=put(resident, info)))
            self.files.append(root/"q38_overlap29"/f"rank-{r}.json")
            put(self.files[-1], dict(info, frames=frames, source=header["source"],
                                     core=site["tw_lean.py"], vtc=site["vtc22.py"]))
        for mock in (patch.dict(c.STEPS, {c.Q64: (1, 2)}),
                     patch.object(j.p.b.z, "STEPS", (1, 2)),
                     patch.object(c, "LEAN", site["tw_lean.py"]),
                     patch.dict(c.LIVE, {c.Q64: site["tw_live.py"]}),
                     patch.dict(c.VTC, {c.Q64: site["vtc22.py"]})):
            mock.start()
            self.addCleanup(mock.stop)
        self.clock = j.p.b.z.readers()[1]

    def read(self):
        return c.rank_clocks(self.root, self.arm["summary"], c.Q64, self.clock,
                             rendered=self.site, arm=self.arm)

    def report(self, old):
        old = dict(old, owner="old", audit="prior", report="sealed")
        with patch.object(c, "historical", return_value=old), patch.object(
                c, "_budgets", return_value={"Q64": {"target_ms_per_cycle": 10}}):
            return c.audit(self.d, self.root, self.arm, self.site, focus=self.focus)

    def test_s35_equivalence(self):
        old = self.read()
        result = self.report(old)
        self.assertEqual([x["slow_physical"] for x in result["samples"]], [5, 2])
        self.assertEqual([x["step"] for x in result["samples"]], [1, 3])
        self.assertEqual(result["comparison"]["matched_sampler_prefixes"], 2)
        self.assertEqual(result["comparison"]["shape_mean_C_minus_resident"]["whole_ms"], 0)
        self.assertFalse(result["formal"])
        self.assertEqual(set(result["frontier"]), {"0", "20", "30"})
        self.assertNotIn(pin(b"a"), json.dumps(result, allow_nan=False))
        ctx = SimpleNamespace(rendered=self.site, length=c.Q64)
        with patch.object(j.p.b.z.base, "_CORE29", c.LEAN), patch.object(j.p.b.z, "CORE", c.LEAN):
            report = j.p.b.z.readers()[2](ctx, self.root.parent, self.arm, self.focus)
        self.assertEqual(result["rank_sha256"], report["rank_sha256"])
        for sample, ref in zip(result["samples"], report["samples"]):
            self.assertEqual({k: sample[k] for k in ref}, ref)
            self.assertAlmostEqual(sum(sample["partition_ms"].values()), sample["whole_ms"])
            self.assertGreater(sum(sample["nested_ms"].values()), 0)

    def test_partial_or_missing_interval(self):
        x = json.loads(self.files[3].read_bytes())
        e = x["frames"][0]["ms"]
        for key in ("4/vtc.start", "4/vtc.end", "4/ba.start", "4/fla.end",
                    "fia.start", "3/gdn.end", "2/ar2.2.end", "2/gate.start"):
            t = e.pop(key)
            put(self.files[3], x)
            with self.subTest(key=key), self.assertRaises((ValueError, RuntimeError)):
                self.read()
            e[key] = t

    def test_guarded_fallback_not_zero_or_comparable(self):
        old = self.read()
        x = json.loads(self.files[3].read_bytes())
        e = x["frames"][0]["ms"]
        for event in ("4/vtc.start", "4/vtc.end"):
            del e[event]
        put(self.files[3], x)
        result = self.report(old)
        first = result["samples"][0]
        self.assertEqual(first["observed"]["vtc"], 3)
        self.assertEqual(first["vtc_marked_consumer_layers_by_rank"][3], [4, 6])
        self.assertNotIn("vtc", first["slow_rank_ms"])
        self.assertNotIn("C_minus_resident_ms", result["comparison"]["pairs"][0])
        self.assertEqual(result["comparison"]["matched_shapes"], 1)

    def test_prefix_and_shape_are_distinct(self):
        x = self.read()
        y = deepcopy(x)
        y["owner"] = "new"
        y["trace"]["outcomes"][0][0][2] = pin(b"other-output")
        result = c.compare(x, y)
        self.assertEqual(result["matched_shapes"], 2)
        self.assertEqual(result["matched_sampler_prefixes"], 1)
        y["trace"]["outcomes"][0][1][4] = pin(b"other-draft")
        self.assertEqual(c.compare(x, y)["matched_sampler_prefixes"], 0)
        y["trace"]["layout"][0].reverse()
        result = c.compare(x, y)
        self.assertEqual(result["matched_shapes"], 1)
        self.assertEqual(result["equal_heights"], 2)
        self.assertNotIn("C_minus_resident_ms", result["pairs"][0])

    def test_binding_and_coverage(self):
        x = json.loads(self.files[2].read_bytes())
        for key, value in (("pid", 112), ("rank", 3), ("source", pin(b"?")),
                           ("physical", 5), ("frames", x["frames"][1:])):
            put(self.files[2], dict(x, **{key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.read()
        for key, value in (("n", 7184), ("index", 2), ("layout", pin(b"bad")), ("projections", 62)):
            bad = deepcopy(x)
            bad["frames"][0][key] = value
            put(self.files[2], bad)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.read()
        put(self.files[2], x)
        self.arm["summary"]["resident"][0]["pid"] += 1
        with self.assertRaisesRegex(ValueError, "resident worker"):
            self.read()
        self.arm["summary"]["resident"][0]["pid"] -= 1
        self.arm["summary"]["trace_sha256"]["sample-0.jsonl"] = pin(b"other")
        with self.assertRaisesRegex(ValueError, "evidence digest"):
            self.read()

    def test_focus(self):
        old = self.read()
        self.focus[1]["extra"] = 1
        with self.assertRaisesRegex(ValueError, "focus pin"):
            self.report(old)
        self.focus.pop()
        with self.assertRaisesRegex(ValueError, "focus coverage"):
            self.report(old)


if __name__ == "__main__":
    unittest.main()

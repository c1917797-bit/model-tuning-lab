"""CPU-only synthetic coverage for S98. No service data or NPU required."""
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import match98 as m


TAIL = [(10, 0, 0, 3, 6, 70.), (11, 1, 7168, 3, 5, 800.),
        (12, 0, 0, 3, 5, 300.), (13, 0, 0, 3, 6, 90.),
        (14, 0, 0, 3, 3, 180.), (15, 0, 0, 2, 4, 70.),
        (16, 0, 0, 4, 7, 120.), (17, 0, 0, 1, 2, 65.)]
ARM = dict(first_step=10, last_step=17, steps=8, wall_s=2.8, log_sha256="test",
           decode_s=.895, counts=dict(decode_2x=4, decode_other=3, mixed_large_even=1),
           seconds=dict(decode_2x=.295, decode_other=.6))


class TestMatch(unittest.TestCase):
    def test_against_unrestricted_brute_force(self):
        # Include crossed pairings in the independent oracle.
        for n in range(1, 5):
            for left in combinations(range(6), n):
                right = sorted(set(range(6))-set(left))
                for radius in m.WINDOWS:
                    def score(pairs):
                        return -len(pairs), sum(abs(i-j) for i, j in pairs), pairs
                    feasible = [tuple(zip(a, b)) for k in range(min(n, len(right))+1)
                                for a in combinations(left, k) for b in permutations(right, k)
                                if radius is None or all(abs(i-j) <= radius for i, j in zip(a, b))]
                    self.assertEqual(m.optimal(left, right, radius), min(feasible, key=score))

    def test_no_reuse_no_cross_stratum_no_prompt(self):
        c = m.r.census(TAIL, ARM)
        data = m.sensitivity(TAIL, ARM, c)
        self.assertEqual(data["all_single_steps"], 1)
        self.assertEqual(data["non_full_steps"], 3)
        self.assertEqual(data["greedy"]["pairs"], [(12, 13), (14, 10)])
        tight = data["windows"]["1"]
        self.assertEqual(tight["pairs"], [(12, 13)])
        self.assertEqual(tight["unmatched_steps"], [14, 16])
        self.assertEqual(tight["common_with_s78"], 1)
        self.assertAlmostEqual(tight["conditional_saved_s"], .21)
        for name in ("2", "4", "unbounded"):
            result = data["windows"][name]
            self.assertEqual(result["pairs"], [(12, 10), (14, 13)])
            self.assertEqual(result["max_distance"], 2)
            self.assertEqual(result["total_distance"], 3)
            self.assertAlmostEqual(result["conditional_saved_s"], .32)
            self.assertEqual(result["delta_on_common_s"], 0.)
            self.assertEqual(result["all_single_count"], 1)
        with self.assertRaisesRegex(ValueError, "census drift"):
            m.sensitivity(TAIL, ARM, dict(c, matched={}))

    def test_min_distance_changes_support_and_signed_contrast(self):
        # A late target may be closer than the one the S78 greedy visit chose.
        self.assertEqual(m.optimal([3, 4], [2, 5, 10], None), ((3, 2), (4, 5)))
        self.assertEqual(m.optimal([1, 4], [5], None), ((4, 5),))
        value = m.summarize({4: (3, 5, 70.)}, {5: (3, 6, 80.)}, [(4, 5)])
        self.assertAlmostEqual(value["conditional_saved_s"], -.01)
        self.assertIsNone(m.summarize({}, {}, [])["conditional_saved_s"])
        self.assertEqual(m.optimal([], [1], 1), ())
        self.assertEqual(m.optimal([2], [], None), ())
        self.assertEqual(m.optimal([2], [1, 3], 1), ((2, 1),))
        for a, b in (([1, 1], [2]), ([2], [2]), ([5, 4], [3])):
            with self.assertRaises(ValueError):
                m.optimal(a, b, 2)
        with self.assertRaisesRegex(ValueError, "reuse"):
            m.summarize({4: (3, 5, 70.), 6: (3, 5, 50.)},
                        {5: (3, 6, 80.)}, [(4, 5), (6, 5)])

    def test_rebuild_s78_then_read_both_tiers(self):
        # Keep the mock host entirely in memory. All four logs, the S65
        # report and the original S78 JSON export are bound by digest.
        d = Path(__file__).resolve().parent
        files = {}
        def bind(path, raw):
            files[path] = raw
            return sha256(raw).hexdigest()
        def checked(path, pin):
            if path not in files:
                return real(path, pin)
            self.assertEqual(sha256(files[path]).hexdigest(), pin)
            return files[path]
        real = m.r.checked
        ledger, sources = {}, {}
        for n in (32, 64):
            group = dict(remaining_s=.8)
            sources[n] = []
            for role, wall in (("A", 2.6), ("B", 2.8)):
                folder = role+str(n)
                log = folder+"\n"+"".join(
                    f"Iteration({i}): {p} context requests, {c} context tokens, "
                    f"{count} generation requests, {g} generation tokens, "
                    f"iteration elapsed time: {ms} ms\n" for i, p, c, count, g, ms in TAIL)
                pin = bind(d.parent/folder/"server.stdout", log.encode())
                sources[n].append((folder, pin))
                group[role] = dict(ARM, wall_s=wall, log_sha256=pin)
            ledger["Q"+str(n)] = group
        s65 = bind(d/"tw65-budget.G2ooYd9s"/"report.json", json.dumps(ledger).encode())
        path = d/"tw78-geometry.exwLf521"/"report.json"
        with patch.object(m.r, "S65", s65), patch.object(m.r, "checked", checked), \
             patch.object(m.r.w, "SOURCES", sources), patch.object(m.r.w, "read", return_value=ledger):
            s78 = bind(path, (json.dumps(m.r.read(d), sort_keys=True)+"\n").encode())
            with patch.object(m, "REPORT", s78):
                result = m.read(d)
                self.assertFalse(result["formal"] or result["numerical_admission"]
                                 or result["causal_attribution"] or result["throughput_claim"])
                json.dumps(result, allow_nan=False)
                for tier in ("Q32", "Q64"):
                    section = result[tier]
                    self.assertNotIn("conditional_remaining_s", section["A"]["greedy"])
                    self.assertAlmostEqual(section["B"]["windows"]["2"]["conditional_remaining_s"], .48)
                    self.assertAlmostEqual(section["B"]["windows"]["2"]["required_mixed_ms_per_cycle"], 32.)
            with patch.object(m, "REPORT", bind(path, b"{}")):
                with self.assertRaisesRegex(ValueError, "S78 report drift"):
                    m.read(d)


if __name__ == "__main__":
    unittest.main()

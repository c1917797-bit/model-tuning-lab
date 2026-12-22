"""CPU fixtures for the four-arm review. No service or real request data."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cache41 as cache
import cross67 as x
import trace63 as t


def fixture():
    # 327 other steps, then 512 positions. Preserve the focus offset and
    # absolute position. Unrelated draft choices are not needed in this test.
    leads = [["p"+str(i), 32768, 2, 1] for i in range(11)]
    frames = [leads]*327
    focus, events = [], []
    for pos in range(1, 513):
        step, start = pos+327, 32768+pos-2
        q = 2 if pos > 1 else 1
        frames.append(leads+[["focus", start, q, q-1], ["tail", 32768, 1, 0]])
        events.append(NS(step=step, slot=11, offset=22, start=start, length=q,
                         role="rejected" if pos > 1 else "prefill"))
        focus.append(dict(position=pos, step=step, slot=11, flat=22, hidden="h"*64,
                          logits="e"*64, top="f"*64, choice="0"*64))
    point = cache.Point("b"*64, "NONE", (1,)*13, bytes(32*128))
    item = t.Map(896, "c"*64, [[j*2+1,j*2+2] for j in range(13)])
    return NS(layout=frames, events=events, focus=focus, outputs=[0]*len(frames),
              drafts=[0]*len(frames), ranks=[[point]*len(frames) for _ in range(4)],
              maps=[[item]*len(frames) for _ in range(4)])


def alter(s, channel, ranks):
    step, layer, kind = channel
    idx = cache.LAYERS.index((layer, kind))*32
    for r in ranks:
        pt = s.ranks[r][step-1]
        data = bytearray(pt.states)
        data[idx] ^= 1
        s.ranks[r][step-1] = pt._replace(states=bytes(data))


class Cross(unittest.TestCase):
    def setUp(self):
        self.arms = [fixture() for _ in range(4)]
        for a in self.arms[1:3]:
            for code in x.EARLY:
                alter(a, code, [0])
            for code in x.PIVOT:
                alter(a, code, range(4))
            for row in a.focus[494:]:
                row.update(hidden="a"*64, logits="d"*64)

    def summaries(self):
        pairs = {x.KEYS[i]+"_"+x.KEYS[j]: x.pair(t, s, self.arms[j], cache.LAYERS)
                 for i, s in enumerate(self.arms) for j in range(i+1, 4)}
        joint = x.joint(t, self.arms, cache.LAYERS, pairs)
        self.assertNotRegex(json.dumps([pairs,joint]), "[a-f0-9]{64}")
        return pairs, joint

    def test_native_variability_and_mixed_equivalence(self):
        pairs, j = self.summaries()
        self.assertEqual(len(pairs), 6)
        self.assertEqual(pairs["A60_B64"]["changed_steps"], 0)
        diff = pairs["A60_A64"]
        self.assertEqual(diff["first"], dict(step=805, layer=46, field="ssm", ranks=[0]))
        self.assertEqual(diff["first_822"]["layer"], 12)
        self.assertEqual(diff["changed_813_821"], 0)
        self.assertEqual(diff["focus"]["hidden"], dict(first=495, count=18))
        self.assertEqual(j["equivalent_by_rank"]["805_L46_ssm"], ["ABBA","AAAA","AAAA","AAAA"])
        self.assertEqual(j["focus_samples"]["495"]["hidden"], "ABBA")
        self.assertEqual(j["native_822_L12_L15_and_495"], "seen_without_candidate")

    def test_native_equal_not_exculpatory(self):
        self.arms[2] = fixture()
        pairs, j = self.summaries()
        self.assertIsNone(pairs["A60_A64"]["first"])
        self.assertEqual(j["native_822_L12_L15_and_495"], "not_reproduced_in_native_pair")
        self.assertFalse(any(x.FLAGS.values()))

    def test_guard_prefix(self):
        for kind in ("layout", "metadata", "draft", "post_forward_event"):
            arm = fixture()
            if kind == "layout":
                arm.layout[821] = arm.layout[821][:-1]
            elif kind == "draft":
                arm.drafts[821] = 4
            elif kind == "post_forward_event":
                arm.outputs[820] = 5
            else:
                arm.ranks[3][821] = arm.ranks[3][821]._replace(mode="FULL")
            self.arms[2] = arm
            pairs, j = self.summaries()
            p = pairs["A60_A64"]
            self.assertEqual(p["prefix"], 821)
            self.assertEqual(p["stopped_at"]["field"], kind)
            self.assertIsNone(p["differing_ranks"]["822_L12_ssm"])
            self.assertNotIn("495", j["focus_samples"])
            self.assertEqual(j["native_822_L12_L15_and_495"], "unknown")

    def test_row_evidence_not_a_read(self):
        link = dict(accepted=False, state_expected=False, next_step=806,
                    next_paired=True, matches_next_depth_slot=False, read_observed=None)
        hit = dict(request="request-04", step=805, field="ssm", layer=46, rank=0,
                   slot=2, role="draft", A=dict(link), B=dict(link), private="a"*64)
        doc = dict(rows=dict(paired_steps=66, changed_rows=21, first_by_step=[hit]))
        out = x.evidence_rows(doc)
        self.assertTrue(out["first_at_selected_steps"][0]["both_skip_by_depth"])
        self.assertNotIn("private", json.dumps(out))
        for k, v in (("matches_next_depth_slot", None), ("accepted", True), ("next_paired", False)):
            hit["B"] = dict(link, **{k:v})
            self.assertFalse(x.evidence_rows(doc)["first_at_selected_steps"][0]["both_skip_by_depth"])

    def test_readers_restored_after_error(self):
        with self.assertRaises(RuntimeError):
            with x.local_readers(Path(__file__).resolve().parent) as (m, _):
                self.assertIsNot(m.b.cache41, cache)
                self.assertIs(m.b.cache41, sys.modules["cache41"])
                raise RuntimeError("simulate failed re-read")
        self.assertIs(sys.modules["cache41"], cache)


class Seal(unittest.TestCase):
    def test_late_and_changed_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()/"D"
            root = d/x.S64
            relay = root/"relay64"
            relay.mkdir(parents=True)
            (relay/"identity").write_bytes(b"2156636 703236227\n")
            for name in ("plan.json", "launch.sha256"):
                (root/name).write_bytes(b"1")
            starts, log = {}, []
            for role, name in x.MAIN.items():
                o = d.parent/name
                o.mkdir()
                (o/"exit_code").write_bytes(b"0\n")
                (root/(role+".exit")).write_bytes(b"0\n" if role == "Aobs" else b"2\n")
                seal = root/(role+".start")
                seal.write_bytes(json.dumps(dict(owner=name)).encode())
                starts[role] = x.pin(seal)
                for path in (seal, root/(role+".evidence"), root/(role+".json"), o/"SHA256SUMS"):
                    if path != seal:
                        path.write_bytes(b"{}")
                    log.append(x.pin(path)+"  "+path.name)
            (relay/"log").write_bytes("\n".join(log).encode())
            with patch.multiple(x, PLAN=x.pin(root/"plan.json"), LAUNCH=x.pin(root/"launch.sha256"),
                                START=starts, NATIVE={}):
                with self.assertRaises(ValueError):
                    x.terminal(d)
                (relay/"exit").write_bytes(b"2\n")
                self.assertEqual(x.terminal(d)[1], 2)
                (root/"Bobs.evidence").write_bytes(b"[]")
                with self.assertRaises(ValueError):
                    x.terminal(d)

    def test_no_private_payloads_in_stdout(self):
        def bad(_):
            print("client token")
            raise ValueError("private content")
        for fake in (bad, lambda _: dict(private="a"*64)):
            output = StringIO()
            with patch.object(x,"review",side_effect=fake), patch.object(sys,"argv",["cross67","."]), \
                 redirect_stdout(output):
                self.assertEqual(x.main(), 1)
            self.assertFalse(json.loads(output.getvalue())["complete"])
            self.assertNotIn("private", output.getvalue())
            self.assertNotIn("client token", output.getvalue())


if __name__ == "__main__":
    unittest.main()

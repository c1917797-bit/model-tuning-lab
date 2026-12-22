"""S63 synthetic local tests. No network, runtime plugins or real prompts."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cache41 as c
import state62 as r
import trace63 as t


KEY, OTHER = "a"*64, "b"*64
NAMES = {KEY: t.FOCUS, OTHER: "request-14"}


def fixture(offset=0):
    layout, events, focus, points, maps = [], [], [], [], []
    for pos in range(1, 513):
        start = 32768+pos-2
        q = 2 if pos > 1 else 1
        role = "rejected" if q == 2 else "prefill"
        depth = 1 if q == 2 else 0
        layout.append([[OTHER, start, q, q-1], [KEY, start, q, q-1]])
        events.append(NS(step=pos, slot=1, start=start, length=q, offset=q, role=role))
        focus.append(dict(position=pos, step=pos, slot=1, flat=q, hidden=KEY,
                          logits=KEY, top=KEY, draft=KEY, choice=KEY))
        mode = "FULL" if pos > 1 else "NONE"
        points.append(c.Point("c"*64, mode, (depth, depth), bytes(32*len(c.LAYERS))))
        j = offset+10+int(start+q-1 >= 33152)
        maps.append(t.Map(896, "d"*64 if offset else KEY,
                          [list(range(1, q+1)), list(range(j, j+q))]))
    return NS(layout=layout, events=events, focus=focus, ranks=[list(points) for _ in range(4)],
              maps=[list(maps) for _ in range(4)], outputs=[1]*512, drafts=[1]*512)


def change(v, step, layer, field, rank):
    channels = c.LAYERS.index((layer, field))
    point = v.ranks[rank][step-1]
    states = bytearray(point.states)
    states[channels*32] ^= 1
    v.ranks[rank][step-1] = point._replace(states=bytes(states))


class Windows(unittest.TestCase):
    def setUp(self):
        self.x, self.y = fixture(), fixture(100)

    def report(self):
        report = t.analyze(self.x, self.y, NAMES, c.LAYERS)
        self.assertNotRegex(json.dumps(report, allow_nan=False), "[a-f0-9]{64}")
        return report

    def test_equal_writes_with_different_physical_mapping(self):
        result = self.report()
        self.assertIsNone(result["first"])
        self.assertEqual(result["changed_steps"], 0)
        self.assertEqual(result["physical_maps"]["ssm_index_differences"], 4*512)
        self.assertTrue(result["active_hashes_equal_on_full_trajectory"])
        self.assertEqual(result["positions"]["495"]["A"]["absolute_input"], 33261)
        self.assertEqual(result["positions"]["495"]["KV"]["prior_write_step"], 494)
        self.assertFalse(any(row["first"] for row in result["window"]))

    def test_layer_then_channel_then_rank_and_repeated_changes(self):
        for rank in (2, 3):
            change(self.y, 493, 7, "k", rank)
        change(self.y, 493, 7, "v", 1)
        change(self.y, 493, 8, "conv", 0)
        change(self.y, 494, 7, "k", 2)
        change(self.y, 494, 3, "k", 3)
        change(self.y, 495, 0, "ssm", 1)
        self.y.focus[494]["hidden"] = "e"*64
        result = self.report()
        self.assertEqual(result["first"], dict(step=493, layer=7, field="k", ranks=[2, 3]))
        self.assertEqual(len(result["first_per_layer_channel"]), 5)
        self.assertEqual(result["kinds"]["k"], dict(changed_steps=2, changed_rank_layer_hashes=4))
        self.assertEqual(result["changed_steps"], 3)
        self.assertEqual([x["step"] for x in result["changed_batches"]], [493, 494, 495])
        self.assertEqual([x["first"]["layer"] for x in result["changed_batches"]], [7, 3, 0])
        self.assertEqual(result["before_first_or_prefix_end"]["modes"], {"NONE": 1, "FULL": 491})
        position = result["positions"]["495"]
        self.assertFalse(position["same_sample"]["hidden"])
        self.assertEqual(position["first_cache_step_minus_sample_step"], -2)
        self.assertEqual(position["KV"]["nearest_earlier_changed_batch"]["step"], 494)
        self.assertEqual(position["GDN"]["at_step"]["layer"], 0)
        self.assertEqual(result["first_batch"][1]["working_block"], 37)
        self.assertEqual(result["first_batch"][1]["matching_ssm_slot_ranks"], [])
        self.assertEqual(result["first_batch"][1]["request"], t.FOCUS)

    def test_layout_metadata_and_input_guard_do_not_resume_later(self):
        for reason in ("layout", "metadata", "draft", "post_forward_event", "length"):
            with self.subTest(reason=reason):
                self.y = fixture()
                if reason == "layout":
                    self.y.layout[2].reverse()
                elif reason == "metadata":
                    point = self.y.ranks[1][2]
                    self.y.ranks[1][2] = point._replace(depths=(1, 2))
                elif reason == "draft":
                    self.y.drafts[2] = 2
                elif reason == "post_forward_event":
                    self.y.outputs[1] = 2
                else:
                    self.y.layout = self.y.layout[:2]
                    # Compare the prefix directly. No later focus event is present.
                    size, why = t.common(self.x, self.y)
                    self.assertEqual((size, why), (2, dict(step=3, field="length")))
                    continue
                change(self.y, 3, 0, "ssm", 0)
                change(self.y, 4, 0, "ssm", 0)
                result = self.report()
                self.assertEqual(result["comparable_steps"], 2)
                self.assertEqual(result["stopped_at"]["field"], reason)
                self.assertIsNone(result["first"])
                self.assertNotIn("same_sample", result["positions"]["495"])
                self.assertFalse(result["active_hashes_equal_on_full_trajectory"])

    def test_output_mismatch_does_not_hide_same_forward(self):
        self.y.outputs[494] = 2
        change(self.y, 495, 12, "conv", 1)
        change(self.y, 496, 0, "ssm", 3)
        result = self.report()
        self.assertEqual(result["comparable_steps"], 495)
        self.assertEqual(result["first"]["layer"], 12)
        self.assertEqual(result["changed_steps"], 1)
        self.assertTrue(result["positions"]["495"]["comparable"])
        self.assertFalse(result["positions"]["506"]["comparable"])


class Receipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name).resolve()/"D"
        self.owner = self.d.parent/t.B
        self.stage = self.d/t.S62
        self.relay = self.stage/"relay62"
        self.relay.mkdir(parents=True)
        self.root = self.owner/"Bobs"
        self.root.mkdir(parents=True)
        self.native = self.d.parent/t.A
        self.native.mkdir()
        (self.relay/"identity").write_bytes(b"2151478 703106065\n")
        (self.stage/"launch.sha256").write_bytes(b"synthetic launch")
        (self.stage/"audit-exit").write_bytes(b"2\n")
        (self.owner/"owner.procstat").write_bytes(b"2152679 (worker main) S "+b"0 "*18+b"703140252\n")
        (self.owner/"started_target_clock").write_bytes(b"2026-12-22T21:13:41Z\n")
        for path in (self.native, self.owner):
            (path/"exit_code").write_bytes(b"0\n")
        (self.root/"ENTRY_PLAN.json").write_bytes(b"{}")
        paths = [self.stage/k for k in ("start", "audit.json", "evidence")]+[self.owner/"SHA256SUMS"]
        for path in paths:
            path.write_bytes(b"test\n")
        (self.relay/"log").write_bytes(b"".join(
            (t.pin(path)+"  "+path.name+"\n").encode() for path in paths))
        mock = patch.multiple(t, LAUNCH=t.pin(self.stage/"launch.sha256"),
                              ENTRY=t.pin(self.root/"ENTRY_PLAN.json"))
        mock.start()
        self.addCleanup(mock.stop)

    def test_expected_negative_is_closed_and_immutable(self):
        with self.assertRaises(ValueError):
            t.terminal(self.d)
        (self.relay/"exit").write_bytes(b"2\n")
        self.assertEqual(t.terminal(self.d), 2)
        with self.assertRaises(ValueError):
            t.existing(self.stage/"missing", b"fixture")
        self.assertFalse((self.stage/"missing").exists())
        (self.stage/"audit.json").write_bytes(b"[]")
        with self.assertRaises(ValueError):
            t.terminal(self.d)

    def test_table_rebinding(self):
        folder = self.root/"q38_cache41"
        folder.mkdir()
        x = fixture()
        hashes = {}
        for i in range(4):
            path = folder/f"rank-{i}.jsonl"
            line = dict(step=1, layout=x.ranks[i][0].layout, page=896, slots="d"*64,
                        sequence=[[[1], 0], [[10], 0]])
            path.write_bytes((json.dumps({"rank": i})+"\n"+json.dumps(line)+"\n").encode())
            hashes[path.name] = t.pin(path)
        doc = dict(ranks=[[points[0]] for points in x.ranks],
                   summary=dict(owner=t.B, candidate=True, trace_sha256=hashes))
        self.assertEqual(t.tables(self.root, c, doc)[3][0].sequence, [[1], [10]])
        path.write_bytes(path.read_bytes()+b"\n")
        with self.assertRaises(ValueError):
            t.tables(self.root, c, doc)

    def test_replay_binding_and_exact_audit_bytes(self):
        # Exercise the isolated callbacks without a remote stage.
        def observed(ctx, owner, role):
            return NS(arm={"view": "B"})

        def repeat(ctx, doc, a, left, owner):
            b = private(f.observed)(ctx, owner, "Bobs")
            cache41.audit(owner/"Bobs", b.arm)
            f.once(self.stage/"evidence", b"test\n")
            return dict(owner=owner.name, diagnostic_exit=2, formal=False,
                        timing_authorized=False, numerical_gate_passed=False)

        (self.stage/"plan.json").write_bytes(r.encoded(dict(native=t.A)))
        path = self.stage/"audit.json"
        path.write_bytes(r.encoded(dict(owner=t.B, diagnostic_exit=2, formal=False,
                                       timing_authorized=False, numerical_gate_passed=False)))
        ctx = NS(prompts=[[i] for i in range(34)])
        def plan(helpers):
            return ctx, {"native": t.A}, "view-A", "left"
        with patch.object(r, "HOME", self.stage), patch.object(r.s, "ROOT", self.d/t.S60), \
             patch.object(r.f, "check_list"), patch.object(r.f, "observed", observed), \
             patch.multiple(r, plan=plan, audit=repeat), patch.object(c, "LENGTH", 32768), \
             patch.object(c, "audit", return_value="right"), patch.object(sys, "path", list(sys.path)), \
             patch.dict(t.os.environ):
            result = t.reopen(self.d, 2)
            self.assertEqual(result[2].arm["view"], "B")
            self.assertEqual((result[3], result[4]), ("left", "right"))
            path.write_bytes(b"stale")
            with self.assertRaises(ValueError):
                t.reopen(self.d, 2)

    def test_cli_preserves_exit_and_redacts_failure(self):
        for prior in (0, 2):
            stream = StringIO()
            with patch.object(sys, "argv", ["trace63.py", str(self.d)]), redirect_stdout(stream), \
                 patch.object(t, "review", return_value={"original_exit": prior}):
                self.assertEqual(t.main(), prior)
                self.assertEqual(json.loads(stream.getvalue())["original_exit"], prior)
        stream = StringIO()
        with patch.object(sys, "argv", ["trace63.py", str(self.d)]), redirect_stdout(stream), \
             patch.object(t, "review", side_effect=ValueError("private_material")):
            self.assertEqual(t.main(), 1)
        self.assertNotIn("private_material", stream.getvalue())
        self.assertFalse(json.loads(stream.getvalue())["complete"])


if __name__ == "__main__":
    unittest.main()

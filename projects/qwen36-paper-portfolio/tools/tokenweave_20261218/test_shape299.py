"""Synthetic, CPU-only contract tests for the mixed-shape audit."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import shape299 as s


def event(step, geo, verify, layers=None):
    p,c,d,g = geo
    hits = s.LAYERS if layers is None else layers
    return dict(event="mixed", step=step, scheduled=c+g, requests=p+d, spec=g-d,
                hits=hits, checked=len(hits) if verify else 0, calls=s.LAYERS, failed=[],
                shape=[g,c,0,g] if hits else None, fallback=dict(layout=48-len(hits)))


def projection(step, n, verify):
    row = dict(step=step, n=n, k=((n+576)//1152)*384, calls=63)
    if verify:
        row.update(checks=189, input_checks=189, failed=[], input_failed=[])
    return row


def trial(rows, verify, layers=None):
    events = [event(i, geo, verify, layers) for i, geo in enumerate(rows, 1)]
    projections = [projection(i, geo[1]+geo[3], verify)
                   for i, geo in enumerate(rows if verify else rows[:1], 1)]
    return s.analyze(rows, events, projections, verify)


FIRST = (1, 7168, 1, 2)
NEW = (1, 7168, 2, 4)


class Coverage(unittest.TestCase):
    def test_inference_is_not_an_observed_projection(self):
        baseline, verify = trial([FIRST], True)
        measured, timing = trial([FIRST, NEW, NEW], False)
        self.assertEqual(verify["projection_checks_each_side_tp4"], 756)
        self.assertEqual(timing["projection_receipts"], 1)
        self.assertEqual(timing["projection_checks_each_side_tp4"], 0)
        self.assertEqual(timing["vtc_hits_tp4"], 3*4*48)
        gaps = s.missing(baseline, measured)
        self.assertEqual(gaps["projection_logged_n"]["missing"], 0)
        self.assertEqual(gaps["projection_eligible_n"]["gaps"], [dict(key=[7172], times=2)])
        self.assertEqual(gaps["vtc_shape"]["missing"], 48)
        self.assertEqual(gaps["vtc_geometry"]["uncovered_occurrences"], 96)
        self.assertEqual(gaps["vtc_shape"]["gaps"],
                         [dict(key=[4,7168,0,4], layers="all48", times_per_layer=2)])
        self.assertIn("eligible", json.dumps(gaps, allow_nan=False))

    def test_geometries_can_share_projection_rows_and_layout(self):
        baseline, _ = trial([FIRST], True)
        measured, _ = trial([(2,7168,1,2)], False)
        gaps = s.missing(baseline, measured)
        self.assertEqual(gaps["projection_eligible_n"]["missing"], 0)
        self.assertEqual(gaps["projection_eligible_geometry"]["missing"], 1)
        self.assertEqual(gaps["vtc_shape"]["missing"], 0)
        self.assertEqual(gaps["vtc_geometry"]["missing"], 48)

    def test_fallback_is_not_a_verified_direct_layer(self):
        baseline, _ = trial([FIRST], True, s.LAYERS[:-1])
        measured, _ = trial([FIRST]*4, False)
        gaps = s.missing(baseline, measured)
        self.assertEqual(gaps["mixed"]["missing"], 0)
        self.assertEqual(gaps["vtc_shape"]["gaps"],
                         [dict(key=[2,7168,0,2], layers=[62], times_per_layer=4)])
        self.assertEqual(gaps["vtc_geometry"]["uncovered_occurrences"], 4)

    def test_clipped_draft_and_no_layout(self):
        end = (1,7168,2,3)
        e = [event(1, FIRST, False), event(2, end, False, [])]
        data, stats = s.analyze([FIRST, end], e, [projection(1,7170,False)], False)
        self.assertEqual(stats["projection_gate_steps"], 1)
        self.assertIn((1,7168,2,3,1), data["mixed"])
        self.assertEqual(sum(data["vtc_geometry"].values()), 48)
        e[-1]["spec"] = 2
        with self.assertRaisesRegex(ValueError, "mixed identity"):
            s.analyze([FIRST, end], e, [projection(1,7170,False)], False)

    def test_no_fabricated_projection_or_failed_verification(self):
        p = projection(1, 7170, True)
        e = event(1, FIRST, True)
        for field, value in (("failed", [1]), ("input_failed", [3]), ("k", 123), ("checks", 188)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                s.analyze([FIRST], [e], [{**p,field:value}], True)
        for field, value in (("checked", 47), ("failed", [0]), ("shape", None),
                             ("shape", [2,7168,7168,0]), ("step", 2), ("calls", s.LAYERS[:4])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                s.analyze([FIRST], [{**e,field:value}], [p], True)
        with self.assertRaisesRegex(ValueError, "projection inventory"):
            s.analyze([FIRST], [event(1,FIRST,False)], [p,p], False)

    def test_warmups_and_engine_gap(self):
        tail = [(1,8064,0,0)]*260+[(1,512,1,2), (0,0,1,1)]
        rows = [(1,512,0,0), (0,0,1,2)] + tail
        log = "\n".join(f"Iteration({i}): {p} context requests, {c} context tokens, "
                        f"{d} generation requests, {g} generation tokens, iteration elapsed time: 23.000 ms"
                        for i,(p,c,d,g) in enumerate(rows))
        self.assertEqual(s.frames(log), tail)
        with self.assertRaisesRegex(ValueError, "continuity"):
            s.frames(log.replace("Iteration(50)", "Iteration(51)"))
        with self.assertRaisesRegex(ValueError, "boundary"):
            s.frames(log.replace("8064 context", "8063 context"))

    def test_capacity_is_reconstructed(self):
        for blocks in (892, 924):
            wire = b"\n".join(json.dumps(dict(values=dict(kv_cache_usage_perc=i/(blocks-1)))).encode()
                              for i in range(25))
            log = f"NPU KV cache size: {int(blocks/83*66048):,} tokens, Maximum concurrency for 66,048 tokens"
            with patch.object(Path, "read_bytes", return_value=wire):
                self.assertEqual(s.pool(Path.cwd(), log), blocks)
                with self.assertRaises(ValueError):
                    s.pool(Path.cwd(), log+" Overriding num_gpu_blocks=924")

    def test_four_rank_agreement(self):
        plugins = {"q38_weave/"+name+".py": "pin"
                   for name in ("vtc22","tw_live","tw_stream","tw_capture","tw_lean")}
        logs = {}
        for i in range(4):
            header = dict(event="init", rank=i, logical=i, physical=i+2, pid=i+1,
                          mode="verify", native={}, sha="pin")
            meta = dict(pid=i+1, rank=i, physical=i+2, buffers=6, verify=True,
                        source="pin", core="pin", reference="pin", capture="pin")
            logs[f"vtc22-{i}.jsonl"] = [header, dict(event="bound", rank=i, layers=s.LAYERS),
                                        dict(event(1,FIRST,True), rank=i)]
            logs[f"rank-{i}.jsonl"] = [meta, projection(1,7170,True)]
        with patch.object(s, "NATIVE", s.tag({})), patch.object(
                Path, "read_bytes", lambda p: "\n".join(map(json.dumps, logs[p.name])).encode()):
            events, projections, pids = s.workers(Path.cwd(), plugins, True)
            self.assertEqual((len(events), len(projections), pids), (1,1,[1,2,3,4]))
            logs["vtc22-3.jsonl"][-1]["hits"] = s.LAYERS[:-1]
            with self.assertRaisesRegex(ValueError, "cross-rank"):
                s.workers(Path.cwd(), plugins, True)


if __name__ == "__main__":
    unittest.main()

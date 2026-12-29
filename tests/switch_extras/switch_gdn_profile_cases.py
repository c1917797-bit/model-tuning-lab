"""Synthetic nanoseconds exercise GDN attribution and rollback only."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_gdn_profile as gdn
    from switch_trial import digest
finally:
    sys.path.pop(0)


class GdnProfile(unittest.TestCase):
    def setUp(self):
        sites = {
            k: dict(source_line=i, implementation="fixture")
            for i, k in enumerate(
                (*gdn.MODULES, gdn.CHUNK, gdn.RECURRENT, gdn.UPDATE, gdn.ORDERING), 1
            )
        }
        sites[gdn.CHUNK]["source_chunk_size"] = 64
        self.proto = dict(sites=sites, scope="offline")
        self.gold = [dict(token_sha256=digest(i)) for i in range(4)]

        def state(name):
            return dict(run_id=digest(name), steps=deepcopy(self.gold))

        runs = []
        cursor = 0
        for i in range(3):
            windows = []
            for step in range(4):
                seq = 1 if step else 5
                for layer in (0, 2):
                    start = cursor + 10
                    cursor = start
                    events = []
                    for name, (ins, outs) in gdn._layout(seq).items():
                        span = 80 if name in (gdn.CHUNK, gdn.RECURRENT) else 10
                        events.append(
                            dict(
                                name=name,
                                input_shapes=ins,
                                output_shapes=outs,
                                start_ns=cursor + 1,
                                end_ns=cursor + 1 + span,
                            )
                        )
                        cursor += span + 1
                    cursor += 3
                    windows.append(
                        dict(
                            layer=layer,
                            step=step,
                            start_ns=start,
                            end_ns=cursor,
                            io_shapes=[[1, seq, 32]] * 2,
                            events=events,
                        )
                    )
            runs.append(dict(**state(i), windows=windows))
        self.raw = dict(
            protocol=deepcopy(self.proto),
            warmup=state("warm"),
            runs=runs,
            restored=state("after"),
            rollback=True,
        )

    def test_prefill_chunk_decode_recurrent_and_residual(self):
        report = gdn.summarize(self.raw, self.proto, self.gold)
        self.assertFalse(
            report["device_requested"]
            or report["service_evidence"]
            or report["deployment_permitted"]
        )
        for phase, name, conv, n in (
            ("prefill", gdn.CHUNK, "conv1d", 6),
            ("decode", gdn.RECURRENT, gdn.UPDATE, 18),
        ):
            row = report["profile"][phase]
            groups = row["groups"]
            self.assertEqual(row["dominant_tracked"], name)
            self.assertEqual(row["gdn_calls"], n)
            self.assertEqual(row["unattributed_ns"], 10 * n)
            self.assertEqual(row["gdn_ns"], 150 * n)
            self.assertEqual(groups[conv]["calls"], n)
            self.assertEqual(groups[name]["exclusive_ns"], 80 * n)
            self.assertEqual(groups[name]["output_shapes"][-1], [1, 4, 8, 128])
            self.assertAlmostEqual(
                sum(g["share"] for g in groups.values()) + row["unattributed_share"], 1
            )
        self.assertEqual(
            report["profile"]["prefill"]["groups"][gdn.CHUNK]["inferred_padding_tokens"], 59
        )

    def test_wrong_path_missing_or_crossing_events_rejected(self):
        for problem in (
            "order",
            "layer",
            "span",
            "cross",
            "state",
            "repeat",
            "shape",
            "source",
            "rollback",
            "partial",
        ):
            raw = deepcopy(self.raw)
            runs = raw["runs"]
            window = runs[1]["windows"][2]
            events = window["events"]
            if problem == "order":
                events[4]["name"] = gdn.CHUNK
            elif problem == "layer":
                window["layer"] = 1
            elif problem == "span":
                events[-1]["end_ns"] = window["end_ns"] + 1
            elif problem == "cross":
                events[1]["start_ns"] = events[0]["end_ns"] - 1
            elif problem == "state":
                raw["restored"]["steps"][0]["token_sha256"] = digest("different")
            elif problem == "repeat":
                runs[1]["run_id"] = runs[0]["run_id"]
            elif problem == "shape":
                events[4]["input_shapes"][-1] = [1, 4, 128, 8]
            elif problem == "source":
                raw["protocol"]["sites"][gdn.RECURRENT]["source_line"] += 1
            elif problem == "rollback":
                raw["rollback"] = False
            else:
                runs.pop()
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                gdn.summarize(raw, self.proto, self.gold)
        with self.assertRaisesRegex(ValueError, "revision"):
            gdn._sites(b"not the pinned file")

    def test_instanced_and_inherited_methods_are_restored_even_on_failure(self):
        class Block:
            def forward(self, x):
                return self.kernel(x)

        block = Block()
        block.kernel = lambda x: x + 1
        old = block.kernel
        pending = []
        with self.assertRaisesRegex(RuntimeError, "interrupt"):
            with (
                gdn._bind(block, "kernel", gdn._child(old, "kernel", pending)),
                gdn._bind(block, "forward", gdn._child(block.forward, "forward", pending)),
            ):
                self.assertEqual(block.forward(2), 3)
                raise RuntimeError("interrupt")
        self.assertNotIn("forward", vars(block))
        self.assertIs(block.kernel, old)
        self.assertEqual([x[0] for x in pending], ["kernel", "forward"])

    def test_replay_recomputes_without_execution_and_rejects_changed_bytes(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(gdn, "_source", return_value=(self.proto, {}, self.gold)),
        ):
            root = Path(tmp) / "probe"
            out = Path(tmp) / "report"
            with patch.object(gdn, "collect", return_value=self.raw):
                expected = gdn.run(root, out=out)
            with patch.object(gdn, "collect", side_effect=AssertionError("ran CPU model")):
                self.assertEqual(gdn.run(root, replay=out), expected)
                file = out / "report.json"
                file.write_bytes(
                    file.read_bytes().replace(b'"rollback": true', b'"rollback": false')
                )
                with self.assertRaisesRegex(ValueError, "replay drift"):
                    gdn.run(root, replay=out)


if __name__ == "__main__":
    unittest.main()

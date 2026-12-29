"""Local dependency tests, using checked synthetic worker schedules only."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(
    sys,
    "path",
    [str(Path(__file__).resolve().parents[2] / "scripts"), str(Path(__file__).parent), *sys.path],
):
    import switch_rewrite_execution_cases as execution
    import switch_rewrite_host as host


def _host(key, kind, thread, start, end, *deps):
    return dict(id=key, kind=kind, thread=thread, start_ns=start, end_ns=end, deps=list(deps))


def _device(rank, index, step, start, end):
    return dict(
        id=f"d{rank}_{index}",
        rank=rank,
        step=step,
        kind="compute",
        label="matmul",
        start_ns=start,
        end_ns=end,
        error_ns=1,
    )


def example():
    group = execution.example()
    execution.verify(group)
    devices = []
    links = {}
    finishes = [[] for _ in group["requests"]]
    for worker in group["execution"]["ranks"]:
        rank = worker["rank"]
        previous = "hlaunch"
        terminal = {}
        for i, window in enumerate(worker["steps"]):
            event = _device(rank, 10 + i, i, window["start_ns"] + 1, window["end_ns"] - 1)
            devices.append(event)
            links[event["id"]] = [previous]
            previous = event["id"]
            for slot, *_ in window["slots"]:
                terminal[slot] = previous
        for slot, key in terminal.items():
            finishes[slot].append(key)
    spans = [
        _host("hlaunch", "launch", 0, 95, 99, "hq", "hc"),
        _host("hq", "queue", 0, 90, 92),
        _host("hc", "compile", 1, 90, 94),
    ]
    return group, devices, dict(group_index=0, host=spans, device_deps=links, finishes=finishes)


def single():
    cfg = dict(execution.CONFIG, tp=1, pp=1, dp=2)
    row = execution.example()["requests"][-1]
    row.update(first_ns=132, last_ns=132, visible_ns=[132], end_ns=145)
    trace = execution.trace([row], [[[[0, 2, 0, 1]]], []], cfg=cfg, index=0)
    trace["ranks"][0]["steps"][0]["end_ns"] = 130
    group = dict(start_ns=90, requests=[row], execution=trace)
    execution.verify(group, cfg)
    devices = [_device(0, 7, 0, 101, 107), _device(0, 8, 0, 109, 120)]
    spans = [_host("h1", "launch", 0, 90, 100), _host("h2", "sync", 0, 121, 135, "d0_8")]
    record = dict(
        group_index=0, host=spans, device_deps={"d0_7": ["h1"], "d0_8": ["d0_7"]}, finishes=[["h2"]]
    )
    return group, devices, record


class Dependencies(unittest.TestCase):
    def test_tp_dp_pp_mixed_steps_and_early_finish(self):
        group, devices, record = example()
        original = deepcopy((group, devices, record))
        events = host.build(group, devices, record)
        self.assertEqual((group, devices, record), original)
        self.assertEqual(len(events), 23)
        self.assertEqual(
            {row["id"] for row in events}, {row["id"] for row in devices + record["host"]}
        )
        by_id = {row["id"]: row for row in events}
        self.assertEqual(
            by_id["d0_10"],
            dict(
                id="d0_10", deps=["hlaunch"], kind="compute", start_ns=11, end_ns=14, label="matmul"
            ),
        )
        self.assertEqual(by_id["d0_12"]["deps"], ["d0_11"])
        self.assertEqual(by_id["hc"]["deps"], [])
        self.assertEqual(by_id["hq"]["deps"], [])
        self.assertEqual(max(row["end_ns"] for row in events), 59)
        self.assertEqual(max(row["end_ns"] for row in group["requests"]) - group["start_ns"], 66)
        for row in events:
            self.assertLess(row["start_ns"], row["end_ns"])
            for key in row["deps"]:
                self.assertLessEqual(by_id[key]["end_ns"], row["start_ns"])
        by_id["d0_10"]["deps"].clear()
        self.assertEqual((group, devices, record), original)

    def test_parallel_branches_one_launch_and_independent_syncs(self):
        group, devices, record = example()
        other = _device(0, 13, 2, 141, 144)
        devices.append(other)
        record["device_deps"][other["id"]] = ["d0_11"]
        record["finishes"][2].append(other["id"])
        for i, links in enumerate(record["finishes"]):
            end = group["requests"][i]["end_ns"]
            key = "hsync" + str(i)
            record["host"].append(_host(key, "sync", 20 + i, end - 2, end, *links))
            record["finishes"][i] = [key]
        result = host.build(group, devices[::-1], record)
        self.assertEqual(len(result), 29)
        self.assertEqual(
            [x["deps"] for x in result if x["id"] in ("d0_12", "d0_13")], [["d0_11"], ["d0_11"]]
        )

    def test_exact_error_boundaries_and_idle_replica(self):
        group, devices, record = single()
        events = host.build(group, devices, record)
        self.assertEqual([n["id"] for n in events], ["h1", "d0_7", "d0_8", "h2"])
        for obj, key, n in (
            (devices[0], "start_ns", 100),
            (devices[1], "start_ns", 108),
            (record["host"][0], "end_ns", 101),
            (record["host"][1], "start_ns", 120),
        ):
            with self.subTest(field=key, value=n):
                old = obj[key]
                obj[key] = n
                with self.assertRaises(ValueError):
                    host.build(group, devices, record)
                obj[key] = old
        devices.append(_device(1, 0, 0, 103, 105))
        record["device_deps"]["d1_0"] = ["h1"]
        with self.assertRaises(ValueError):
            host.build(group, devices, record)

    def test_each_final_rank_must_reach_correct_request(self):
        group, devices, record = example()
        # d0_12 still reaches slot 2. Slot 1 now relies on the earlier step
        # on rank 0 despite correctly depending on all other terminal ranks.
        record["finishes"][1][0] = "d0_11"
        with self.assertRaisesRegex(ValueError, "final worker"):
            host.build(group, devices, record)
        group, devices, record = example()
        record["finishes"][0].append("d4_10")
        with self.assertRaisesRegex(ValueError, "corresponding device"):
            host.build(group, devices, record)
        group, devices, record = example()
        record["finishes"][4] = record["finishes"][3].copy()
        with self.assertRaises(ValueError):
            host.build(group, devices, record)

    def test_device_ids_are_full_activation_ordinals(self):
        group, devices, record = single()
        # Swapping ordinals while keeping the same temporal DAG must not pass.
        devices[0]["id"], devices[1]["id"] = devices[1]["id"], devices[0]["id"]
        record["device_deps"] = {"d0_8": ["h1"], "d0_7": ["d0_8"]}
        record["host"][1]["deps"] = ["d0_7"]
        with self.assertRaisesRegex(ValueError, "index order"):
            host.build(group, devices, record)

    def test_reject_disconnected_host_and_forged_finish(self):
        for kind in ("orphan", "disconnected", "forged_launch", "late", "missing", "duplicate"):
            group, devices, record = single()
            if kind in ("orphan", "disconnected"):
                record["host"].append(_host("hfake", "schedule", 1, 95, 125))
                if kind == "disconnected":
                    record["finishes"][0].append("hfake")
            elif kind == "forged_launch":
                record["host"][1]["kind"] = "launch"
            elif kind == "late":
                record["host"][1]["end_ns"] = 146
            elif kind == "missing":
                record["finishes"] = []
            else:
                record["finishes"][0].append("h2")
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                host.build(group, devices, record)

    def test_unrelated_device_cannot_hide_behind_host_join(self):
        group, devices, record = example()
        devices.append(_device(4, 12, 1, 121, 124))
        record["device_deps"]["d4_12"] = ["hlaunch"]
        record["host"].append(_host("hjoin", "sync", 4, 131, 134, "d4_12", *record["finishes"][0]))
        record["finishes"][0] = ["hjoin"]
        with self.assertRaisesRegex(ValueError, "participating request"):
            host.build(group, devices, record)

    def test_bad_identity_and_incomplete_steps(self):
        group, devices, record = example()
        for row, key, val in (
            (record, "group_index", 1),
            (record, "group_index", False),
            (record["host"][0], "id", "h/invalid"),
            (record["host"][1], "thread", True),
            (devices[0], "id", "d00_10"),
            (devices[0], "rank", 1),
            (devices[0], "step", 1),
            (devices[0], "error_ns", False),
            (devices[0], "kind", "launch"),
            (devices[0], "label", ""),
            (record["host"][2], "thread", 0),
        ):
            with self.subTest(key=key, val=val):
                old = row[key]
                row[key] = val
                with self.assertRaises(ValueError):
                    host.build(group, devices, record)
                row[key] = old
        with self.assertRaises(ValueError):
            host.build(group, devices + devices[:1], record)
        with self.assertRaises(ValueError):
            host.build(group, devices[1:], record)
        del record["device_deps"]["d0_10"]
        with self.assertRaisesRegex(ValueError, "coverage"):
            host.build(group, devices[1:], record)

    def test_midstream_visibility_and_launch_requirements(self):
        group, devices, record = example()
        group["requests"][2]["visible_ns"][1] = 125
        with self.assertRaisesRegex(ValueError, "token delivery"):
            host.build(group, devices, record)
        for deps in ([], ["does_not_exist"], ["h1", "h1"], ["h2"], ["d0_7"]):
            group, devices, record = single()
            record["device_deps"]["d0_7"] = deps
            with self.subTest(deps=deps), self.assertRaises(ValueError):
                host.build(group, devices, record)
        group, devices, record = single()
        record["host"][0]["kind"] = "schedule"
        with self.assertRaisesRegex(ValueError, "without a launch"):
            host.build(group, devices, record)


if __name__ == "__main__":
    unittest.main()

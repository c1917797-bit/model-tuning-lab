"""CPU contract tests for S88. Explicit target stream waits and fake HCCL."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

import lane88 as s
import test_joint41 as fixture
from test_weave import Queue


class Lane(unittest.TestCase):
    setUpClass = classmethod(fixture.Replay.setUpClass.__func__)
    prep = fixture.Replay.prep

    def setUp(self):
        fixture.Replay.setUp(self)
        self.waits = []
        original = Queue.wait_event

        def wait(target, event):
            # An explicit target.wait_event(event) is enqueued on target,
            # even if the caller is still in the lane's context manager.
            api = target.device
            self.waits.append((target, event, api.active))
            with api.stream(target):
                original(target, event)
        for p in (patch.object(Queue, "wait_event", wait),
                  patch.dict(os.environ, HCCL_DETERMINISTIC="true")):
            p.start()
            self.addCleanup(p.stop)
        self.fake._C = NS(_distributed_c10d=NS(ProcessGroupHCCL=NS(Options=NS)))

    def engine(self):
        lib = s.engine()
        lib.weights = lambda n: ("wo", "wup", "wq") if n == 5 else s.j.select37.weights(n)
        names = lib.choices("goz", s.MODE)
        spec = lib.spec(dict.fromkeys(lib.KEYS.values(), 2), names, 5)
        table = {str(step): [spec]*4 for step, _, _ in self.geom}
        return lib, lib.configure(self.prev, self.geom, table, names, None)

    def inputs(self, n=7184, fault=None):
        t, dist, d, stream, norm = self.prep(n)
        api = t.npu
        lane = api.Stream()
        t.device = lambda _, rank: torch.device("cpu")
        api.mem_get_info = Mock(side_effect=[(1500, 2000), (1100, 2000)])
        def group(name):
            return NS(_get_backend=lambda dev: NS(get_hccl_comm_name=lambda rank: name))
        world, aux = group("world"), group("private")
        dist.group = NS(WORLD=world)
        dist.get_backend = lambda: "hccl"
        dist.get_world_size = lambda: 4
        dist.get_rank = lambda group=None: 0
        dist.new_group = Mock(return_value=aux)
        dist.get_process_group_ranks = lambda group: [0, 1, 2, 3]
        state = NS(aux=aux, world=world, lane=lane, sums=[], flags=[], wake=[], barriers=[])
        dist.barrier = lambda: state.barriers.append(len(state.sums))

        def reduce(x, group=None):
            if x.dtype == torch.int32:
                if group is not None:
                    state.wake.append(group)
                    x.fill_(10)
                else:
                    state.flags.append(int(x.item()))
                    x.mul_(4)
                return
            self.assertIs(api.active, lane if group is aux else stream)
            self.assertTrue(group is aux or group is None)
            state.sums.append((group is aux, len(x)))
            api.op("ar", x, 4)
            x.mul_(2)
            if group is aux:
                if fault == "raise":
                    api.active.clock += 30
                    raise RuntimeError("private failure")
                if fault == "flip":
                    x.view(torch.int16)[0, 0] ^= 1
        dist.all_reduce = reduce
        return (t, dist, d, stream, norm), state

    def test_exact_preflight_and_fences(self):
        lib, cfg = self.engine()
        self.assertEqual(cfg["stage"], s.MODE)
        self.assertEqual(cfg["pin"], s.j.identity({k:v for k,v in cfg.items() if k != "pin"}))
        self.assertEqual(cfg["ar_pieces"], 6)
        args, state = self.inputs()
        t, dist, _, stream, _ = args
        trace = {}
        row = lib.kernels(cfg, self.geom, 17, 0, trace)[0](*args)
        self.assertEqual(row["full"], {"C": [], "Z": []})
        c, z = [row["calls"][a] for a in "CZ"]
        self.assertEqual(z, c[:8]+c[10:12]+c[8:10]+c[12:])
        self.assertEqual([x[0] for x in z[6:14]],
                         ["wup", "act", "wup", "act", "wd", "ar", "wd", "ar"])
        self.assertEqual([n for _, n in state.sums], [2304, 2304, 2576]*4)
        self.assertEqual([i for i,(alt, _) in enumerate(state.sums) if alt], [8])
        self.assertEqual(state.flags, [1, 1])
        self.assertEqual(state.wake, [state.world, state.aux])
        self.assertEqual(trace["lane88"]["counts"], [5, 1])
        self.assertEqual(trace["lane88"]["resources"]["free_delta_bytes"], 400)
        self.assertEqual(dist.new_group.call_args.kwargs["pg_options"].hccl_config,
                         {"hccl_buffer_size": s.BUFFER})

        # O2's producer event is shared with the original comm queue.
        # O0's Norm event is also consumed by main at acquire(0).
        main, lane = t.npu.main, state.lane
        ready, done = [event for dst, event, _ in self.waits if dst is lane]
        self.assertIs(ready.sender, main)
        self.assertIs(done.sender, stream)
        self.assertIn((stream, ready, stream), self.waits)
        self.assertIn((main, done, main), self.waits)
        joins = [event for dst,event,_ in self.waits if dst is stream and event.sender is lane]
        self.assertEqual(len(joins), 1)
        self.assertEqual(joins[0].time, max(ready.time, done.time)+4)
        self.assertEqual(len(main.waits), 2*6)
        self.assertTrue(all(q is stream for op, q, _ in t.npu.calls if op == "norm"))

    def test_no_retry_and_lane_join_on_failure(self):
        lib, cfg = self.engine()
        args, state = self.inputs(fault="raise")
        with self.assertRaisesRegex(RuntimeError, "private failure"):
            lib.kernels(cfg, self.geom, 17, 0, {})[0](*args)
        self.assertEqual(len(state.sums), 9)
        self.assertEqual(state.flags, [1])
        api = args[0].npu
        self.assertIs(api.current_stream(), api.main)
        self.assertGreaterEqual(api.main.clock, state.lane.clock)
        self.assertEqual(api.main.clock, api.comm.clock)
        self.assertEqual(sum(dst is api.comm and e.sender is state.lane for dst,e,_ in self.waits), 1)

    def test_aux_bit_difference_stops_before_bursts(self):
        lib, cfg = self.engine()
        args, state = self.inputs(fault="flip")
        sess = lib.session(cfg, self.geom, self.geom, 0)
        with patch.object(s.m.screen.base, "burst", side_effect=AssertionError):
            rec = sess.execute(*args)
        self.assertFalse(rec.get("complete"))
        self.assertEqual(rec["full"]["C"], [])
        self.assertIn("ar1", rec["full"]["Z"])
        self.assertEqual(state.flags, [1, 0])
        self.assertEqual(sess.passed, 0)

    def test_reject_bad_policy_placement_and_communicator(self):
        with self.assertRaises(RuntimeError):
            s.source("bad", s.MODE)
        with self.assertRaises(RuntimeError):
            s.source(s.ORIGINAL+s.ANCHOR*2, s.MODE)
        with self.assertRaises(RuntimeError):
            s.source(s.ORIGINAL+s.ANCHOR, "unknown")
        with self.assertRaises(RuntimeError):
            s.schedule(dict(policy=s.NAMES["Z"], pieces=[2304, 2688, 2176]))
        args, state = self.inputs()
        t, dist, _, stream, _ = args
        with self.assertRaisesRegex(RuntimeError, "stream identities"):
            s.private_bind(t, dist, stream, stream, state.aux, [0, 0])
        dist.get_process_group_ranks = lambda group: [0, 2, 1, 3]
        with self.assertRaisesRegex(RuntimeError, "aux rank"):
            s.resources(t, dist, stream, 0)
        lib, cfg = self.engine()
        args, state = self.inputs()
        bind = s.private_bind
        def drift(t, dist, stream, lane, aux, counts):
            counts[0] = 2
            return bind(t, dist, stream, lane, aux, counts)
        with patch.object(s, "private_bind", drift), self.assertRaisesRegex(RuntimeError, "third SUM"):
            lib.kernels(cfg, self.geom, 17, 0, {})[0](*args)
        self.assertEqual(state.flags, [1])
        self.assertEqual(len(state.sums), 6)

    def test_retained_and_timed_bursts_and_review(self):
        lib, cfg = self.engine()
        frames = [dict(step=i, layer=l, rows=n) for i,l,n in self.geom]
        sess = lib.session(cfg, frames, self.geom, 0)
        args, state = self.inputs()
        t, dist, _, stream, norm = args
        # The real worker keeps the same device, streams and process groups
        # for both passes. Only the frame payload is replaced.
        rows = []
        for f in sess:
            data = self.prep(f["rows"])[2]
            row = sess.execute(t, dist, data, stream, norm)
            self.assertTrue(row["complete"])
            rows.append(dict(row, **f))
        self.assertEqual(len(rows), 8)
        self.assertEqual(dist.new_group.call_count, 1)
        self.assertEqual(len(state.wake), 2)
        self.assertEqual(len(state.flags), 4*2*16)
        self.assertEqual(len(state.barriers), 4*2*15)
        self.assertEqual(len(state.sums), 4*2*91*6)
        self.assertEqual(sum(alt for alt,_ in state.sums), 364)
        self.assertEqual(len(state.lane.waits), 364*2)
        for j, row in enumerate(rows):
            note = row["chain32"]["lane88"]
            expected = 1 if j < 4 else 90
            self.assertEqual(note["cycles"], expected)
            self.assertEqual(note["counts"], [5*expected, expected])
            if j < 4:
                continue
            self.assertEqual([x["order"] for x in row["samples"]], [list("CZ"), list("ZC")]*7)
            for rec in row["trace"].values():
                self.assertEqual(rec["failed"], [[]]*6)
            for sample in row["samples"]:
                for arm, rec in sample["values"].items():
                    self.assertEqual(rec["failed"], [[]])
                    rec.update(peak=100, burst_ms=60 if arm == "C" else 54,
                               wall_ms=61 if arm == "C" else 55)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"results"
            out.mkdir()
            (root/"exit_code").write_text("0")
            def review():
                for rank in range(4):
                    doc = dict(rank=rank, physical=rank+2, config=cfg, frames=deepcopy(rows))
                    for f in doc["frames"]:
                        info = f["chain32"]
                        info.update(rank=rank, physical=rank+2)
                        info["lane88"]["resources"]["rank"] = rank
                    (out/f"rank-{rank}.json").write_text(json.dumps(doc))
                with patch.object(lib.runner.tw_inputs, "private"):
                    return lib.review(out, cfg)
            ok = review()
            self.assertEqual(ok["exact_chain_checks"], 2272)
            self.assertEqual(ok["per_rank_z_private_calls"], 364)
            self.assertEqual(ok["eligible_for_holdout"], {"Z":True})
            self.assertFalse(ok["formal"] or ok["service_eligibility"] or ok["model_claim"])
            rows[4]["samples"][12]["values"]["Z"]["peak"] += 1
            self.assertEqual(review()["eligible_for_holdout"], {"Z":False})
            note = rows[4]["chain32"]["lane88"]
            note["counts"][1] -= 1
            with self.assertRaisesRegex(RuntimeError, "lane evidence"):
                review()
            note["counts"][1] += 1
            note["resources"] = dict(note["resources"], second="e"*64)
            with self.assertRaisesRegex(RuntimeError, "group changed"):
                review()


if __name__ == "__main__":
    unittest.main()

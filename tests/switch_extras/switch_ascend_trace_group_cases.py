"""Four local CPU processes. Real Gloo where available, separate FileStore transport on Windows."""

from datetime import timedelta
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import switch_ascend_trace_reader_cases as fx

with patch.object(sys, "path", [fx.SCRIPTS, *sys.path]):
    import switch_ascend_gloo_preflight as preflight
    import switch_ascend_trace_rpc as rpc
    import switch_state_trace as contract
    from switch_trial import digest


class ShortDecoder(torch.nn.Module):
    def __init__(self, source, lane):
        super().__init__()
        self.source = source
        self.lane = lane
        self.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.ReLU()])
        for layer, other in zip(self.layers, source.layers):
            for name, value in vars(other).items():
                setattr(layer, name, value)
        self.weight = torch.nn.Parameter(torch.arange(32, dtype=torch.bfloat16).reshape(8, 4))
        self.step = 0

    @property
    def model(self):
        return self

    def forward(self, input_ids, positions):
        f = self.source
        h = self.layers[0](self.weight[input_ids])
        f.conv[2].add_(self.lane + 1)
        f.ssm[2].add_(self.lane + 2)
        h = self.layers[1](h)
        for slot in f.fa.slot_mapping.tolist():
            f.k[slot // 2, slot % 2] = slot + self.lane * 16
            f.v[slot // 2, slot % 2] = -slot - self.lane * 16
        self.step += 1
        return h

    def compute_logits(self, h):
        return h.float() @ self.weight.float().T


class StoreExchange(rpc.Gather):
    """Test transport only. Production requires the actual V1 TP group."""

    def __init__(self, store, lane, layout, sample):
        self.store, self.lane, self.layout, self.sample = store, lane, layout, sample
        self.frame, self.op, self.tp = 0, 0, layout["tp"]

    def _all(self, value):
        tag = str(self.op) + "/"
        self.op += 1
        self.store.set(tag + str(self.lane), value.contiguous().view(torch.uint8).numpy().tobytes())
        return [
            torch.frombuffer(bytearray(self.store.get(tag + str(i))), dtype=value.dtype).reshape(
                value.shape
            )
            for i in range(self.tp)
        ]


def _gloo():
    if not dist.is_gloo_available():
        return False
    if sys.platform == "win32":
        try:
            dist.ProcessGroupGloo.create_device(hostname="127.0.0.1")
        except RuntimeError as err:
            if "unsupported gloo device" in str(err):
                return False
            raise
    if sys.platform != "linux":
        return False
    preflight.require_loopback()
    return True


def _exercise(lane, directory, gloo):
    torch.set_num_threads(1)
    store = dist.FileStore(str(Path(directory) / "gloo"), 4)
    store.set_timeout(timedelta(seconds=30))
    if gloo:
        preflight.require_loopback()
        with patch.dict(os.environ, preflight.LOOPBACK):
            dist.init_process_group(
                "gloo", store=store, rank=lane, world_size=4, timeout=timedelta(seconds=30)
            )
    try:
        f = fx.ReaderTest()
        f.setUp()
        model = ShortDecoder(f, lane).eval()
        f.runner.model = model
        view = f.start()
        ids = [1, 4, 2]
        spec = dict(f.spec, vocab_size=8)
        case = dict(model=dict(dtype="BF16", structure=dict(f.layout, hidden_size=4)))
        join = (
            rpc.Gather(dist.group.WORLD, lane, f.layout, digest("local-group"))
            if gloo
            else StoreExchange(store, lane, f.layout, digest("local-group"))
        )
        obs = rpc.trace.Observer(
            model,
            view.layers,
            view,
            spec=spec,
            prompt_ids=ids,
            request_id="r",
            device="cpu",
            gather=join,
        ).install()
        try:
            with torch.inference_mode():
                for step in range(3):
                    if step:
                        f.schedule(step)
                    h = model(torch.tensor(ids), torch.arange(3 + step - len(ids), 3 + step))
                    scores = model.compute_logits(h[-1:])
                    ids = [int(scores.argmax(-1).item())]
                    obs.sample(ids[0])
                    prev = obs.steps[step - 1] if step else None
                    contract._step(obs.steps[-1], step, case, spec, prev, paged=True)
                    with f.assertRaisesRegex(ValueError, "conv"):
                        contract._step(obs.steps[-1], step, case, spec, prev)
                # Same tensor size in every worker but one different logical layer.
                with f.assertRaisesRegex(ValueError, "before gather"):
                    join(
                        dict(key=f.k[:1], value=f.v[:1]),
                        kind="full_attention",
                        index=int(lane == 2),
                        length=5,
                    )
        finally:
            record = obs.release()
            f.doCleanups()
        assert record["complete"] and record["released"] and record["scope"] == "offline"
        assert not hasattr(model, rpc.trace._ATTR) and join.frame == 10
        expected = (
            torch.tensor(
                [[n + j * 16 for n in (12, 13, 14, 15, 4)] for j in range(4)], dtype=torch.bfloat16
            )[None, :, :, None]
            .expand(1, 4, 5, 2)
            .contiguous()
        )
        assert record["steps"][-1]["layers"][1]["key"] == rpc.trace._fingerprint(expected)
        # Exercise the same tensor fixture on both transports. FileStore is never Gloo proof.
        with torch.inference_mode():
            fixture = (
                rpc.Gather(dist.group.WORLD, lane, preflight.LAYOUT, digest("fixture"))
                if gloo
                else StoreExchange(
                    dist.PrefixStore("fixture", store), lane, preflight.LAYOUT, digest("fixture")
                )
            )
            preflight.exercise(fixture, rpc)
        (Path(directory) / str(lane)).write_text(
            json.dumps(
                dict(run=record["run_id"], steps=digest(record["steps"]), scope=record["scope"])
            )
        )
    finally:
        if gloo:
            dist.destroy_process_group()


class Group(unittest.TestCase):
    def test_tp4_filestore_and_inconsistent_layer_order(self):
        self._run(False)

    def test_tp4_gloo_and_inconsistent_layer_order(self):
        if not _gloo():
            self.skipTest("requires Linux loopback and Gloo support")
        self._run(True)

    def _run(self, gloo):
        with tempfile.TemporaryDirectory() as folder:
            ctx = multiprocessing.get_context("spawn")
            jobs = [ctx.Process(target=_exercise, args=(i, folder, gloo)) for i in range(4)]
            try:
                for p in jobs:
                    p.start()
                deadline = time.monotonic() + 90
                for p in jobs:
                    p.join(max(0, deadline - time.monotonic()))
                self.assertEqual([p.exitcode for p in jobs], [0] * 4)
            finally:
                for p in jobs:
                    if p.is_alive():
                        p.terminate()
                        p.join(5)
            rows = [json.loads((Path(folder) / str(i)).read_text()) for i in range(4)]
            self.assertEqual(len({r["run"] for r in rows}), 4)
            self.assertEqual(len({r["steps"] for r in rows}), 1)
            self.assertEqual({r["scope"] for r in rows}, {"offline"})

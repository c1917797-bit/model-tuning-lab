"""Synthetic short traces for CPU replay only. No permit, service or lease evidence."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_ascend_trace_driver_cases as fx

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_patch_parity as parity
    from switch_trial import digest


def observation(ticket, index, *, worker_sha256=None, internal=None):
    """Build one deterministic fixture. A separate lifecycle fixture supplies active identities."""
    spec = ticket["integration_request"]["state_probe"]
    case = ticket["case"]
    tp = case["baseline"]["tp"]
    dims = case["model"]["structure"]
    worker_sha256 = worker_sha256 or fx.driver.rpc.pins()["observer"]
    internal = internal or f"unit{index}-0123abcd"
    steps = []
    for i in range(1 + spec["decode_steps"]):
        length = spec["prompt_tokens"] + i
        layers = []
        for n, kind in enumerate(spec["layer_types"]):

            def tensor(role, shape):
                return dict(
                    shape=shape, dtype="BF16", sha256=digest(["fixture", i, n, role, shape])
                )

            layer = dict(hidden=tensor("hidden", [1, length if not i else 1, dims["hidden_size"]]))
            if kind == "full_attention":
                for key in ("key", "value"):
                    layer[key] = tensor(
                        key, [1, dims["num_key_value_heads"], length, dims["head_dim"]]
                    )
            else:
                v = dims["linear_num_value_heads"]
                kd, vd = dims["linear_key_head_dim"], dims["linear_value_head_dim"]
                width = 2 * dims["linear_num_key_heads"] * kd + v * vd
                layer["conv"] = tensor("conv", [1, width, dims["linear_conv_kernel_dim"] - 1])
                layer["recurrent"] = tensor("recurrent", [1, v, kd, vd])
            layers.append(layer)
        steps.append(
            dict(
                input_sha256=steps[-1]["token_sha256"] if steps else spec["input_sha256"],
                cache_before_sha256=parity.trace.cache_digest(steps[-1]["layers"])
                if steps
                else None,
                token_sha256=digest([i % spec["vocab_size"]]),
                logits=dict(
                    shape=[1, spec["vocab_size"]],
                    dtype="FP32",
                    sha256=digest(["fixture logits", i]),
                ),
                layers=layers,
            )
        )
    workers = [digest(["worker", index, i]) for i in range(tp)]
    ranks = [
        dict(
            scope="device_capture",
            device=f"npu:{i}",
            rank=i,
            complete=True,
            released=True,
            run_id=digest(["rank", index, i]),
            state_sha256=state,
            worker_sha256=worker_sha256,
            request_sha256=digest(internal),
            steps_sha256=digest(steps),
            frames=(2 * spec["decode_steps"] + 1) * len(spec["layer_types"]),
            mapping_sha256=digest(["cache", i]),
        )
        for i, state in enumerate(workers)
    ]
    return dict(
        scope="device_capture",
        complete=True,
        released=True,
        internal=internal,
        steps=steps,
        run_id=digest([r["run_id"] for r in ranks]),
        workers=workers,
        ranks=ranks,
        job_sha256=digest(["fixture job", index]),
    )


def _ticket():
    base = fx.Driver()
    base.setUp()
    base.case["baseline"].update(
        max_num_batched_tokens=16, max_num_seqs=4, kv_cache_gib=1, prefill_chunk=16
    )
    base.case.update(
        chunked_prefill=True,
        checkpoints=dict(target=dict(weights_sha256=base.spec["weights_sha256"])),
    )
    return dict(
        base.ticket,
        schema="switch-patch-state/v1",
        patch_sha256=digest("patch"),
        integration_request=dict(state_probe=base.spec),
    )


def _run(ticket, index):
    """Replay the actual observe_patch path with the existing CPU engine adapter."""
    spec = ticket["integration_request"]["state_probe"]
    arm = parity.ARMS[index % len(parity.ARMS)]
    pin = ticket["patch_sha256"] if arm == "enabled" else None
    common = dict(
        arm=arm,
        runtime_sha256=digest(["runtime", pin]),
        weights_sha256=spec["weights_sha256"],
        binding_sha256=pin,
    )
    permit = dict(
        common,
        tp=4,
        pins=fx.driver.rpc.pins(),
        patch_sha256=pin,
        index=index,
        ticket_sha256=digest(ticket),
        layout_sha256=digest(fx.driver.shards.make_layout(ticket["case"])),
    )
    engine = fx.Engine(index)
    engine.active = pin
    engine.settings = parity.probe.expected_settings(ticket["case"]["baseline"])
    session = dict(
        common,
        engine=engine,
        timeout_s=30,
        request_id="trial" + str(index),
        fresh=True,
        released=False,
        activation_sha256=digest(["activate", index]),
        worker_pins={},
    )
    with patch.object(fx.driver.probe, "inspect_workers", engine.workers):
        return fx.driver.observe_patch(session, permit, ticket)


def _seal(data):
    pin = digest(data["steps"])
    for rank in data["ranks"]:
        rank["steps_sha256"] = pin


class Parity(unittest.TestCase):
    def setUp(self):
        self.worker = fx.driver.rpc.pins()["observer"]
        self.ticket = _ticket()
        self.rows = [observation(self.ticket, i, worker_sha256=self.worker) for i in range(6)]

    def compare(self, rows):
        return parity.compare(self.ticket, rows, worker_sha256=self.worker)

    def test_driver_order_complete_and_every_prefix(self):
        rows = [_run(self.ticket, i) for i in range(6)]
        for i in range(7):
            report = self.compare(rows[:i])
            self.assertEqual(report["complete"], i == 6)
            self.assertEqual(report["passed"], i == 6)
            self.assertIsNone(report["first_difference"])
            self.assertEqual(report["observed_runs"], i)
            self.assertEqual(report["required_runs"], 6)
            self.assertEqual(report["observations_sha256"], digest(rows[:i]))
            self.assertNotIn("trial0", str(report))
        with self.assertRaises(ValueError):
            self.compare([*rows, rows[0]])

    def test_first_difference_for_each_arm_and_early_stop(self):
        for i in (1, 2, 3, 4, 5):
            rows = deepcopy(self.rows)
            changed = rows[i]
            changed["steps"][1]["layers"][0]["value"]["sha256"] = digest("different")
            changed["steps"][1]["logits"]["sha256"] = digest("also different")
            _seal(changed)
            for result in (self.compare(rows), self.compare(rows[: i + 1])):
                self.assertFalse(result["passed"])
                self.assertEqual(
                    result["first_difference"],
                    dict(arm=parity.ARMS[i % 3], repeat=i // 3, step=1, layer=0, role="value"),
                )

    def test_mixed_layers_paged_cache_does_not_accept_full_conv_history(self):
        case = self.ticket["case"]
        case["model"]["structure"].update(
            linear_layers=1,
            num_hidden_layers=2,
            linear_num_key_heads=4,
            linear_num_value_heads=8,
            linear_key_head_dim=2,
            linear_value_head_dim=4,
            linear_conv_kernel_dim=4,
        )
        self.ticket["integration_request"]["state_probe"]["layer_types"].append("linear_attention")
        rows = [observation(self.ticket, i) for i in range(6)]
        self.assertTrue(self.compare(rows)["passed"])
        change = rows[-1]
        layer = change["steps"][1]["layers"][1]
        layer["recurrent"]["sha256"] = digest("later")
        _seal(change)
        self.assertEqual(
            self.compare(rows)["first_difference"],
            dict(arm="restarted", repeat=1, step=1, layer=1, role="recurrent"),
        )
        layer["conv"]["shape"][-1] = 4
        _seal(change)
        with self.assertRaises(ValueError):
            self.compare(rows)

    def test_invalid_or_reused_observation_including_later_than_failure(self):
        rows = self.rows
        rows[1]["steps"][1]["token_sha256"] = digest([2])
        _seal(rows[1])
        self.assertEqual(self.compare(rows)["first_difference"]["role"], "token_sha256")
        for mutate in (
            lambda x: x.update(job_sha256=rows[0]["job_sha256"]),
            lambda x: x.update(internal=rows[0]["internal"]),
            lambda x: x.update(scope="offline"),
            lambda x: x.update(released=1),
            lambda x: x.update(complete=False),
            lambda x: x.update(run_id=digest("different")),
            lambda x: x.update(internal="changed"),
            lambda x: x.update(permit={}),
            lambda x: x["ranks"].pop(),
            lambda x: x["workers"].reverse(),
            lambda x: x["steps"].pop(),
            lambda x: x["steps"][1].update(cache_before_sha256=digest("wrong previous cache")),
            lambda x: x["steps"][1].update(input_sha256=digest("wrong decode input")),
            lambda x: x["steps"][0]["layers"][0]["hidden"].update(dtype="FP32"),
        ):
            bad = deepcopy(rows[-1])
            mutate(bad)
            _seal(bad)
            with self.assertRaises(ValueError):
                self.compare([*rows[:-1], bad])
        with self.assertRaises(ValueError):
            self.compare([*rows[:-1], rows[0]])

    def test_rank_proofs_and_worker_pins(self):
        for change in (
            dict(frames=1),
            dict(scope="offline"),
            dict(released=False),
            dict(rank=False),
            dict(worker_sha256=digest("other")),
            dict(mapping_sha256="0" * 64),
            dict(device="npu:1"),
            dict(steps_sha256=digest("other")),
            dict(request_sha256=digest("other")),
            dict(state_sha256=self.rows[0]["workers"][0]),
            dict(run_id=self.rows[0]["ranks"][0]["run_id"]),
        ):
            bad = deepcopy(self.rows[-1])
            bad["ranks"][0].update(change)
            bad["workers"][0] = bad["ranks"][0]["state_sha256"]
            bad["run_id"] = digest([r["run_id"] for r in bad["ranks"]])
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                self.compare([*self.rows[:-1], bad])

    def test_unfrozen_input_or_unsupported_execution_mode(self):
        for k, v in (
            ("dp", 2),
            ("pp", 2),
            ("mtp", 1),
            ("prefix_cache", 1),
            ("graph", 1),
            ("max_num_batched_tokens", 2),
            ("prefill_chunk", 2),
            ("max_model_len", 2),
        ):
            with patch.dict(self.ticket["case"]["baseline"], {k: v}), self.assertRaises(ValueError):
                self.compare(self.rows)
        for change in (dict(prompt_ids=[1, 4, 3]), dict(patch_sha256=None), dict(schema="older")):
            with patch.dict(self.ticket, change), self.assertRaises(ValueError):
                self.compare(self.rows)
        self.ticket["case"]["checkpoints"]["target"]["weights_sha256"] = digest("other")
        with self.assertRaises(ValueError):
            self.compare(self.rows)

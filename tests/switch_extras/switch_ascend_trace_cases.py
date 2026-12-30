"""Exercise real PyTorch hooks and cache reads on a tiny eager CPU decoder only."""

from contextlib import contextmanager
from importlib import import_module
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_ascend_trace as controller
    import switch_ascend_trace_worker as worker
    import switch_state_trace as contract
    from switch_trial import digest


class Cache:
    def __init__(self):
        # Deliberately non-monotone page order, unused slots and a dirty tail.
        self.pages = [2, 0, 3]
        self.slots = [4, 5, 0, 1, 6]
        self.k = torch.full((4, 2, 1, 2), float("nan"))
        self.v = torch.full_like(self.k, float("nan"))
        self.conv = torch.full((4, 6, 2), float("nan"))
        self.recurrent = torch.full((4, 1, 2, 2), float("nan"))
        self.slot = 1
        self.edit = None

    def append(self, value, positions):
        for row, pos in zip(value, positions.tolist()):
            b, s = divmod(self.slots[pos], 2)
            self.k[b, s, 0] = row[:2]
            self.v[b, s, 0] = row[2:]
        self.conv[self.slot] = value[-1, :2].expand(6, -1)
        self.recurrent[self.slot] = value[-1].reshape(1, 2, 2)

    def read(self, rid, layer, kind, length):
        row = dict(request_id=rid, layer=layer, length=length)
        if kind == "full_attention":
            row.update(
                key=self.k,
                value=self.v,
                block_ids=self.pages[: (length + 1) // 2],
                slot_mapping=self.slots[:length],
            )
        else:
            row.update(
                conv=self.conv, recurrent=self.recurrent, slot=self.slot, state_index=self.slot
            )
        if self.edit:
            self.edit(row)
        return row


class Split(torch.nn.Module):
    def forward(self, h):
        return h * 0.25, h * 0.75


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Split(), torch.nn.ReLU()])
        self.weight = torch.nn.Parameter(torch.arange(32, dtype=torch.float32).reshape(8, 4) / 32.0)
        self.cache = Cache()
        self.skip = False

    def forward(self, input_ids, positions):
        value = self.weight[input_ids]
        h, r = self.layers[0](value)
        value = h + r
        if not self.skip:
            value = self.layers[1](value)
        self.cache.append(value, positions)
        return value

    def compute_logits(self, h):
        return h[-1:] @ self.weight.T


class AscendTrace(unittest.TestCase):
    def setUp(self):
        self.ids = [1, 4, 2]
        probe = dict(
            input_sha256=digest(self.ids),
            prompt_tokens=3,
            weights_sha256=digest("isolated model"),
            vocab_size=8,
            decode_steps=2,
            repeats=2,
        )
        self.layout = ["linear_attention", "full_attention"]
        self.case = dict(
            state_probe=probe,
            baseline=dict(max_model_len=16),
            model=dict(
                dtype="FP32",
                layer_types=self.layout,
                structure=dict(
                    linear_layers=1,
                    full_layers=1,
                    num_hidden_layers=2,
                    hidden_size=4,
                    num_key_value_heads=1,
                    head_dim=2,
                    linear_num_key_heads=1,
                    linear_num_value_heads=1,
                    linear_key_head_dim=2,
                    linear_value_head_dim=2,
                    linear_conv_kernel_dim=2,
                ),
            ),
        )
        self.spec = contract.freeze(self.case, self.layout)
        self.model = Decoder().eval()

    def observer(self):
        return worker.Observer(
            self.model,
            self.model.layers,
            self.model.cache.read,
            spec=self.spec,
            prompt_ids=self.ids,
            request_id="unit",
            device="cpu",
        )

    @contextmanager
    def installed(self):
        old = self.model.compute_logits
        probe = self.observer().install()
        try:
            with torch.inference_mode():
                yield probe
        finally:
            self.result = probe.release()
            self.assertTrue(self.result["released"])
            self.assertEqual(self.result["scope"], "offline")
            self.assertEqual(self.model.compute_logits, old)
            self.assertFalse(hasattr(self.model, worker._ATTR))
            self.assertNotIn("compute_logits", vars(self.model))
            self.assertTrue(
                all(not m._forward_hooks and not m._forward_pre_hooks for m in self.model.modules())
            )

    def step(self, probe, ids, offset, *, wrong=False):
        h = self.model(
            input_ids=torch.tensor(ids, dtype=torch.long),
            positions=torch.arange(offset, offset + len(ids)),
        )
        logits = self.model.compute_logits(h[-1:])
        token = int(logits.argmax(-1).item())
        probe.sample(token if not wrong else (token + 1) % 8)
        return token

    def cycle(self):
        with self.installed() as p:
            token = self.step(p, self.ids, 0)
            for i in range(2):
                token = self.step(p, [token], 3 + i)
        self.assertTrue(self.result["complete"])
        return dict(run_id=self.result["run_id"], steps=self.result["steps"])

    def test_logical_page_order_hidden_residual_and_exact_contract(self):
        runs = [self.cycle()]
        # A previous invocation populated the padded tail. It must still be ignored.
        runs.append(self.cycle())
        phase = runs[0]["steps"][0]
        self.assertEqual(phase["cache_before_sha256"], None)
        self.assertEqual(
            runs[0]["steps"][1]["cache_before_sha256"], contract.cache_digest(phase["layers"])
        )
        weight = self.model.weight[self.ids].detach()
        self.assertEqual(phase["layers"][0]["hidden"], worker._fingerprint(weight.unsqueeze(0)))
        self.assertEqual(
            phase["layers"][1]["key"],
            worker._fingerprint(weight[:, :2].contiguous().view(1, 1, 3, 2)),
        )
        self.assertEqual(
            phase["layers"][1]["value"],
            worker._fingerprint(weight[:, 2:].contiguous().view(1, 1, 3, 2)),
        )
        self.assertEqual(phase["layers"][0]["conv"]["shape"], [1, 6, 2])
        self.assertEqual(phase["layers"][0]["recurrent"]["shape"], [1, 1, 2, 2])
        work = dict(state_probe=self.spec, case_sha256=digest(self.case))
        doc = dict(
            schema="switch-state-trace/v1",
            arm="native",
            scope="offline",
            request_sha256=digest(work),
            producer_sha256=worker.code_pin(),
            runs=runs,
            weights_sha256=self.spec["weights_sha256"],
            runtime_sha256=digest("cpu"),
            input_sha256=digest(self.ids),
        )
        summary = contract.summarize(doc, work, self.case, "native", None, set())
        self.assertEqual(summary["scope"], "offline")
        doc["runs"][1]["steps"][2]["layers"][1]["key"]["sha256"] = digest("tampered")
        with self.assertRaisesRegex(ValueError, "non-deterministic"):
            contract.summarize(doc, work, self.case, "native", None, set())

    def test_reject_stale_pages_slots_owner_and_storage(self):
        for marker, edit in (
            ("owner", lambda r: r.update(request_id="other")),
            ("length", lambda r: r.update(length=9)),
            ("linear", lambda r: r.update(state_index=2) if r["layer"] == 0 else None),
            ("pages", lambda r: r.update(block_ids=[2, 2]) if r["layer"] == 1 else None),
            ("out of bounds", lambda r: r.update(block_ids=[2, 99]) if r["layer"] == 1 else None),
            (
                "dirty tail",
                lambda r: r.update(slot_mapping=[4, 5, 0, 1]) if r["layer"] == 1 else None,
            ),
            ("aliased", lambda r: r.update(value=r["key"]) if r["layer"] == 1 else None),
        ):
            self.model.cache.edit = edit
            with self.subTest(marker), self.assertRaises(ValueError), self.installed() as probe:
                self.step(probe, self.ids, 0)
            self.assertFalse(self.result["complete"])
        self.model.cache.edit = None
        self.cycle()

    def test_reject_cache_mutation_between_actual_forwards(self):
        for role in ("k", "v", "conv", "recurrent"):
            with (
                self.subTest(role),
                self.assertRaisesRegex(ValueError, "cache changed"),
                self.installed() as probe,
            ):
                token = self.step(probe, self.ids, 0)
                data = getattr(self.model.cache, role)
                data[2 if role in ("k", "v") else 1].add_(1)
                self.step(probe, [token], 3)

    def test_input_sampling_and_layer_failures_always_restore(self):
        with self.assertRaisesRegex(ValueError, "final forward token"), self.installed():
            h = self.model(torch.tensor(self.ids), torch.arange(3))
            self.model.compute_logits(h[:1])
        with self.assertRaisesRegex(ValueError, "logical positions"), self.installed() as p:
            self.step(p, self.ids, 1)
        with self.assertRaisesRegex(ValueError, "greedy"), self.installed() as p:
            self.step(p, self.ids, 0, wrong=True)
        with self.assertRaisesRegex(ValueError, "input IDs"), self.installed() as p:
            self.step(p, self.ids, 0)
            self.step(p, [0], 3)
        self.model.skip = True
        with self.assertRaisesRegex(ValueError, "missing decoder"), self.installed() as p:
            self.step(p, self.ids, 0)
        self.model.skip = False
        with self.installed() as p:
            with self.assertRaises(ValueError):
                self.observer().install()
            self.step(p, self.ids, 0)
        self.assertFalse(self.result["complete"])
        self.cycle()

    def test_cpu_cannot_be_submitted_for_service(self):
        self.cycle()
        with self.assertRaisesRegex(ValueError, "actual NPU"):
            controller._observe(dict(device=torch.device("cpu")), {}, {})
        with self.assertRaises(ValueError):
            worker._fingerprint(torch.tensor([float("inf")]))
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            tensor = torch.tensor([1, 2], dtype=dtype)
            self.assertNotEqual(worker._fingerprint(tensor), worker._fingerprint(tensor.flip(0)))

    def test_controller_rejects_parallel_and_unapproved_activation_then_cpu(self):
        case = json.loads((ROOT / "configs/switch_joint.json").read_bytes())
        case["hardware"]["hbm_gib"] = 256
        case["checkpoints"] = dict(target=dict(weights_sha256=self.spec["weights_sha256"]))
        case["state_probe"] = self.case["state_probe"]
        binding = dict(
            active=["test"],
            checks=dict(
                test=dict(covers=["model"], delivery="configuration", settings=case["baseline"])
            ),
        )
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bindings.json"
            activated = []

            @contextmanager
            def cpu(arm, permit):
                activated.append(arm)
                yield dict(
                    device=torch.device("cpu"), activation_sha256=digest("cpu"), request_id="unit"
                )

            def collect(authorize):
                path.write_text(json.dumps(binding))
                layout = ["linear_attention"] * 48 + ["full_attention"] * 16
                work = dict(
                    schema="switch-integration-request/v1",
                    resumable=True,
                    layers=64,
                    case_sha256=digest(case),
                    target_sha256=case["model"]["config_sha256"],
                    weight_index_sha256=case["model"]["weight_index_sha256"],
                    checkpoints_sha256=digest(case["checkpoints"]),
                    baseline_sha256=digest(case["baseline"]),
                    selected=[
                        dict(name="test", mode="adapt", covers=["model"], route="configuration")
                    ],
                    state_probe=contract.freeze(case, layout),
                )
                ticket = dict(
                    schema=controller.state.SCHEMA,
                    action="review_integration",
                    required_scope="service",
                    service_evidence=False,
                    device_requested=False,
                    deployment_permitted=False,
                    phase="quote",
                    expected_runtime_sha256=None,
                    case=case,
                    integration_request=work,
                    request_sha256=digest(work),
                    state_probe=case["state_probe"],
                    prompt_ids=self.ids,
                )
                controller.collect(
                    root,
                    ticket,
                    ticket_sha256=digest(ticket),
                    runtime_sha256=digest("test"),
                    author="local",
                    authorize=authorize,
                    activate=cpu,
                )

            case["baseline"]["pp"] = 2
            with self.assertRaisesRegex(ValueError, "single TP group"):
                collect(digest)
            case["baseline"]["pp"] = 1
            with self.assertRaisesRegex(ValueError, "not authorized"):
                collect(lambda req: None)
            self.assertFalse(activated)
            with self.assertRaisesRegex(ValueError, "metered V1"):
                collect(digest)
            self.assertEqual(activated, ["native"])
            activated.clear()
            case["baseline"].update(tp=1, kv_cache_gib=32)
            with self.assertRaisesRegex(ValueError, "not authorized"):
                collect(lambda req: None)
            self.assertFalse(activated)
            with self.assertRaisesRegex(ValueError, "actual NPU"):
                collect(digest)
            self.assertEqual(activated, ["native"])
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_zip_source_pin_matches_local_and_import_is_inert(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.zip"
            with ZipFile(path, "w") as archive:
                archive.write(worker.__file__, "isolated_trace.py")
            with patch.object(sys, "path", [str(path), *sys.path]):
                module = import_module("isolated_trace")
                self.addCleanup(sys.modules.pop, "isolated_trace", None)
            self.assertEqual(module.code_pin(), worker.code_pin())
            self.assertFalse(hasattr(self.model, worker._ATTR))

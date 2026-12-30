"""Private CPU-only fixtures for paired metering, real instance hooks and denial paths."""

from copy import deepcopy
from hashlib import sha256
import inspect
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import switch_ascend_probe_cases as workers
from switch_ascend_engine_cases import _fixture, inv
from switch_rewrite_preflight_cases import prepare_test

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_trace_host as job
    import switch_arch
    from switch_trial import digest


def _pair(root):
    _, profiles = prepare_test(root)
    refs = {}
    for side, role in (("source", "old"), ("target", "new")):
        d = root / role
        p = profiles[role]
        p.pop("synthetic")
        p["model"]["framework"] = "isolated-test"
        p["baseline"].update(tp=2, dp=1)
        p["hardware"].update(devices=2, tp_group_size=2)
        (d / "generation_config.json").write_text('{"eos_token_id":257}')
        path = d / "config.json"
        path.write_text(
            json.dumps(dict(json.loads(path.read_text()), dtype="bfloat16", num_key_value_heads=2))
        )
        weights = d / "model.safetensors"
        raw = weights.read_bytes()
        n = int.from_bytes(raw[:8], "little")
        items = json.loads(raw[8 : 8 + n])
        offset = 0
        for name, item in items.items():
            if name.endswith(("k_proj.weight", "v_proj.weight")):
                item["shape"][0] = 4
            end = offset + 2 * math.prod(item["shape"])
            item.update(dtype="BF16", data_offsets=[offset, end])
            offset = end
        new = json.dumps(items).encode()
        new += b" " * (-len(new) % 8)
        weights.write_bytes(
            len(new).to_bytes(8, "little")
            + new
            + bytes(offset - 1)
            + bytes([int(side == "source")])
        )
        info = job.state.checkpoint.inventory(d)
        arch = switch_arch.inspect_config(d)
        p["model"].update(
            dtype="BF16",
            config_sha256=info["config_sha256"],
            layer_types=arch["layer_types"],
            structure=arch["features"],
            parameter_count=info["parameter_count"],
        )
        refs[side] = job.state.checkpoint.pin(info, p["model"]["name"], "test")
    case = profiles["new"]
    case["checkpoints"] = refs
    case["space"] = {k: [v] for k, v in case["baseline"].items()}
    cat = dict(
        source_sha256=arch["sha256"],
        target_sha256=arch["sha256"],
        checkpoints_sha256=digest(refs),
        reviewed=True,
        evidence="test data",
        cost_unit="hours",
        interactions=[],
        options={"fit": dict(mode="adapt", kind="configuration", cost=1, covers=arch["nodes"])},
    )
    ticket = job.state.prepare(
        root / "old", root / "new", case, cat, prompt_ids=[1, 2], decode_steps=2, repeats=2
    )
    return ticket


class Engine:
    """Synthetic collective transport. Each rank runs tiny, real CPU forward hooks."""

    released = True
    closed = False

    def __init__(self):
        import torch

        self.workers = [workers.Worker(i) for i in range(4)]
        for w in self.workers:
            w.vllm_config.parallel_config.tensor_parallel_size = 4
            w.vllm_config.speculative_config = None
            w.vllm_config.model_config.enforce_eager = True
            w.model_runner.model = torch.nn.Sequential(torch.nn.Linear(2, 2)).eval()

    def collective_rpc(self, method, *, args, timeout):
        out = []
        for w in self.workers:
            api = NS(getpid=lambda: 100 + w.rank)
            with patch.object(workers.rank, "os", api), patch.object(job.binding, "os", api):
                out.append(method(NS(worker=w), *args))
        return out

    def has_unfinished_requests(self):
        return False

    def close(self):
        self.closed = True
        return self.released

    def verify(self):
        return dict(pid=4, template_sha256=digest("template"), eos=2)

    def drive(self, n=3):
        import torch

        with torch.no_grad():
            for _ in range(n):
                for w in self.workers:
                    w.model_runner.model(torch.ones(1, 2))


class StateHost(unittest.TestCase):
    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name)
        env = patch.object(sys, "path", [SCRIPTS, *sys.path])
        env.start()
        self.addCleanup(env.stop)
        for obj, name, fn in (
            (workers.probe, "clock_domain", lambda: workers.CLOCK),
            (workers.rank, "clock_domain", lambda: workers.CLOCK),
            (workers.rank, "identity", lambda w: dict(workers.where(w), world=4)),
        ):
            ctx = patch.object(obj, name, fn)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.engine = Engine()
        method = type(self.engine.workers[0].model_runner.model[0]).forward
        path = Path(inspect.getfile(method))
        match = dict(
            file=path.name,
            source_sha256=sha256(path.read_bytes()).hexdigest(),
            symbol=method.__qualname__,
            positional=2,
            keywords=[],
        )
        self.records = dict(
            active=["interface"],
            checks=dict(
                interface=dict(delivery="upstream", covers=["ffn"], interfaces=dict(ffn=match))
            ),
        )
        c = self.contract = dict(
            settings=dict(workers.CFG, tp=4, mtp=0, chunked_prefill=True),
            steps=3,
            repeats=2,
            hardware_sha256=digest("hardware"),
            runtime_sha256=digest("runtime"),
            image_sha256=digest("image"),
            ticket_sha256=digest("ticket"),
            weights_sha256=digest("target"),
            binding_sha256=job._binding_pin(self.records),
            layout_sha256=digest("layout"),
            pins=job.rpc.pins(),
            timeout_s=10,
            template_sha256=digest("template"),
            stop_ids=[2],
            scripts=dict(ascend_trace_binding=job.binding.code_pin()),
        )
        shared = self.root / "shared"
        shared.mkdir(mode=0o700)
        g = self.grant = dict(
            schema="switch-ascend-grant/v1",
            scope="cpu_test",
            hardware_sha256=c["hardware_sha256"],
            review_sha256=digest(c),
            resources=[6, 7, 8, 9],
            allocation_sha256=digest("grant"),
            expires_unix_ns=time.time_ns() + 60 * 10**9,
            limit_ns=60 * 10**9,
        )
        self.meter = job.Meter(shared, grant=g, grant_sha256=digest(g))
        self.owner = job._Supervisor(
            self.meter, c, self.records, workers.pins(), self.root, digest, lambda: self.engine
        )

    def permit(self, i):
        c = self.contract
        return dict(
            arm="native" if i < 2 else "adapted",
            index=i % 2,
            nonce=digest(["nonce", i]),
            action="service_state_probe",
            tp=4,
            layout_sha256=c["layout_sha256"],
            pins=c["pins"],
            worker_sha256=c["pins"]["observer"],
            runtime_sha256=c["runtime_sha256"],
            weights_sha256=c["weights_sha256"],
            ticket_sha256=c["ticket_sha256"],
            binding_sha256=c["binding_sha256"] if i >= 2 else None,
        )

    def attempt(self, i, steps=3):
        self.engine = Engine()
        p = self.permit(i)
        self.assertEqual(self.owner.authorize(p), digest(p))
        with self.owner.activate(p["arm"], p) as session:
            self.assertFalse(session["released"])
            self.engine.drive(steps)
        self.assertTrue(session["released"])
        return session

    def test_paired_charges_invocation_and_rollback(self):
        sessions = [self.attempt(i) for i in range(4)]
        self.assertEqual(len({s["release_sha256"] for s in sessions}), 4)
        self.assertEqual(len({s["activation_sha256"] for s in sessions}), 4)
        bill = self.meter.assert_released()
        self.assertEqual(bill["scope"], "cpu_test")
        self.assertEqual(bill["settlements"], 4)
        self.assertEqual(set(bill["by_purpose_card_ns"]), {"state_native", "state_adapted"})
        for i, row in enumerate(self.meter.state["closed"]):
            raw = json.loads((self.root / f"{i:08d}.json").read_bytes())
            self.assertEqual(raw.pop("sha256"), row["proof_sha256"])
            self.assertEqual(digest(raw), row["proof_sha256"])
            self.assertEqual(raw["released"], True)
            if i >= 2:
                for rank in raw["rollback"]:
                    self.assertFalse(rank["active"])
                    self.assertEqual(list(rank["hits"].values()), [3, 3])
            else:
                self.assertNotIn("active", raw)
        self.assertTrue(
            all(not w.model_runner.model._forward_pre_hooks for w in self.engine.workers)
        )

    def test_failed_release_quarantined(self):
        self.engine.released = False
        p = self.permit(0)
        self.owner.authorize(p)
        with self.assertRaisesRegex(ValueError, "not released"):
            with self.owner.activate("native", p):
                self.engine.drive()
        self.assertIn("quarantined", self.meter.state)
        self.assertTrue(self.meter.report()["pending"])
        self.assertFalse((self.root / "00000000.json").exists())

    def test_expired_after_lock_and_prior_to_engine_is_quarantined(self):
        permit = self.permit(0)
        self.owner.authorize(permit)
        with (
            patch.object(self.meter, "guard", side_effect=[None, ValueError("expired")]),
            self.assertRaisesRegex(ValueError, "expired"),
        ):
            with self.owner.activate("native", permit):
                self.fail("unexpected launch")
        self.assertIn("quarantined", self.meter.state)
        self.assertFalse(self.engine.closed)

    def test_configuration_binding_requires_live_forward_and_does_not_remove_foreign_hook(self):
        worker = self.engine.workers[0]
        model = worker.model_runner.model
        h = model.register_forward_pre_hook(lambda module, args: None)
        self.addCleanup(h.remove)
        original = tuple(model._forward_pre_hooks.items())
        settings = self.contract["settings"]
        record = dict(
            active=["config"],
            checks=dict(
                config=dict(
                    delivery="configuration",
                    settings={k: v for k, v in settings.items() if k != "chunked_prefill"},
                )
            ),
        )

        def dispatch(action, sample=digest("local")):
            return job.binding.dispatch(worker, action, sample, record, settings, 3)

        self.assertTrue(dispatch("install")["active"])
        with self.assertRaisesRegex(ValueError, "foreign"):
            dispatch("abort", digest("foreign"))
        self.engine.drive()
        self.assertEqual(dispatch("release")["hits"], {"root": 3})
        self.assertEqual(tuple(model._forward_pre_hooks.items()), original)
        worker.vllm_config.scheduler_config.max_num_seqs += 1
        with self.assertRaisesRegex(ValueError, "settings"):
            dispatch("install")
        self.assertEqual(tuple(model._forward_pre_hooks.items()), original)

    def test_missing_last_forward_undo_and_charge(self):
        self.attempt(0)
        self.attempt(1)
        with self.assertRaisesRegex(ValueError, "incomplete upstream"):
            self.attempt(2, 2)
        self.assertTrue(self.engine.closed)
        self.assertEqual(self.meter.assert_released()["settlements"], 3)
        for w in self.engine.workers:
            self.assertFalse(hasattr(w, job.binding._ATTR))
            self.assertTrue(all(not m._forward_pre_hooks for m in w.model_runner.model.modules()))

    def test_foreign_arm_approval_or_source_is_rejected(self):
        p = self.permit(0)
        for bad in (
            self.permit(1),
            self.permit(2),
            dict(p, binding_sha256=digest(7)),
            dict(p, tp=2),
            dict(p, layout_sha256=digest(8)),
            dict(p, pins=dict(p["pins"], sources=digest(8))),
        ):
            with self.assertRaisesRegex(ValueError, "unauthorized"):
                self.owner.authorize(bad)
        self.owner.approve = lambda req: digest("denied")
        with self.assertRaisesRegex(ValueError, "denied"):
            self.owner.authorize(p)
        self.assertFalse(self.meter.state["closed"])
        wrong = deepcopy(self.records)
        wrong["checks"]["interface"]["interfaces"]["ffn"]["source_sha256"] = digest("different")
        worker = self.engine.workers[0]
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            job.binding.dispatch(worker, "install", digest(1), wrong, self.contract["settings"], 3)
        self.assertFalse(hasattr(worker, job.binding._ATTR))

    def test_native_authorization_single_use_no_drift(self):
        p = self.permit(0)
        self.owner.authorize(p)
        for candidate in (dict(p, nonce=digest("other")), p):
            with self.assertRaisesRegex(ValueError, "single-use"):
                with self.owner.activate("native", candidate):
                    self.fail("unexpected launch")
        self.assertFalse(self.meter.report()["pending"])

    def test_real_local_preflight_binds_pair_and_map_before_any_device(self):
        ticket = _pair(self.root)
        folder = self.root / "evidence"
        folder.mkdir(mode=0o700)
        item = ticket["integration_request"]["selected"][0]
        check = dict(
            delivery="configuration", covers=item["covers"], settings=ticket["case"]["baseline"]
        )
        (folder / "bindings.json").write_text(
            json.dumps(dict(active=["fit"], checks=dict(fit=check)))
        )
        _fixture(self.root / "image", "0.30.0")
        image = inv.inspect_image(self.root / "image")
        registry = self.root / "registered.json"
        registry.write_text(json.dumps({"0.30.0": image}))
        args = (self.root / "old", self.root / "new", folder, ticket)
        opts = dict(
            ticket_sha256=digest(ticket),
            image=image,
            archive_sha256=sha256(job.host.delivery.build()).hexdigest(),
            hardware_sha256=digest("hardware"),
            physical="6,7",
            visible="0,1",
            resources=[6, 7],
        )
        with (
            patch.object(job.host.launch, "REGISTRY", registry),
            patch.object(job.host.launch, "Engine") as blocked,
        ):
            spec = job.prepare(*args, **opts)
            self.assertEqual(spec["settings"]["tp"], 2)
            self.assertEqual(spec["stop_ids"], [257])
            with self.assertRaisesRegex(ValueError, "visible"):
                job.prepare(*args, **dict(opts, resources=[7, 6]))
            stale = deepcopy(image)
            stale["versions"]["vllm_ascend"] = "0.23.0"
            with self.assertRaisesRegex(ValueError, "reviewed"):
                job.prepare(*args, **dict(opts, image=stale))
            with self.assertRaisesRegex(ValueError, "Linux"):
                job.run(
                    *args,
                    ticket_sha256=digest(ticket),
                    shared=self.root / "shared",
                    grant=self.grant,
                    grant_sha256=digest(self.grant),
                    approve=digest,
                    archive=None,
                    archive_sha256=opts["archive_sha256"],
                    release="0.30.0",
                    author="offline",
                )
            blocked.assert_not_called()


if __name__ == "__main__":
    unittest.main()

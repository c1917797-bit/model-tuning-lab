"""State driver and replay refusal cases. All engine and worker data here are synthetic."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_ascend_trace_driver as driver
    from switch_trial import digest


def tensor(shape):
    return dict(shape=shape, dtype="BF16", sha256=digest(shape))


class Engine:
    sampling_factory = NS

    def __init__(self, trial, bad=None):
        self.trial = trial
        self.pending = False
        self.corrupt = bad
        self.aborted = False
        self.steps = []

    def add_request(self, rid, prompt, params):
        assert params.ignore_eos and params.max_tokens == 2 and params.temperature == 0
        self.rid = rid
        self.ids = prompt["prompt_token_ids"]
        self.pending = True
        return rid + "-0123abcd"

    def abort_request(self, rid):
        assert rid == self.rid
        self.pending = False

    def has_unfinished_requests(self):
        return self.pending

    def step(self):
        first = not self.steps
        self.pending = first
        tokens = [2] if first else [2, 3]
        if self.corrupt == "prefix" and not first:
            tokens[0] = 1
        data = NS(
            index=0, token_ids=tokens, finish_reason=None if first else "length", stop_reason=None
        )
        return [
            NS(
                request_id=self.rid,
                prompt_token_ids=self.ids,
                num_cached_tokens=0,
                finished=not first,
                outputs=[data],
            )
        ]

    def workers(self, *args, **kwargs):
        return [
            dict(
                pid=10 + i,
                device=i,
                stage=0,
                replica=0,
                lane=i,
                rank=i,
                world=4,
                patch_sha256=None,
                state_sha256=digest(["worker", i, self.trial]),
            )
            for i in range(4)
        ]

    def collective_rpc(self, method, *, args, timeout):
        assert method is driver.rpc.dispatch and timeout == 30
        action, job, token = args
        if action == "abort":
            self.aborted = True
            return [True] * 4
        if action == "sample":
            n = len(self.steps)
            layers = [
                dict(
                    hidden=tensor([1, 1 if n else 3, 16]),
                    key=tensor([1, 4, 3 + n, 2]),
                    value=tensor([1, 4, 3 + n, 2]),
                )
            ]
            self.steps.append(
                dict(
                    input_sha256=digest([2] if n else self.ids),
                    token_sha256=digest([token]),
                    logits=tensor([1, 8]),
                    layers=layers,
                    cache_before_sha256=driver.contract.cache_digest(self.steps[0]["layers"])
                    if n
                    else None,
                )
            )
        results = []
        for i in reversed(range(4)):
            run = digest(["run", i, self.trial])
            state = job["workers"][i]
            row = dict(
                rank=i,
                owner=digest(job),
                action=action,
                count=len(self.steps),
                state_sha256=state,
                run_id=run,
            )
            if action == "sample":
                row["step"] = deepcopy(self.steps[-1])
                if i == 2 and self.corrupt == "disagree":
                    row["step"]["layers"][0]["hidden"]["sha256"] = digest("different")
            if action == "release":
                row["observation"] = dict(
                    scope="device_capture",
                    device=f"npu:{i}",
                    rank=i,
                    complete=True,
                    released=not (self.corrupt == "leak" and i == 1),
                    run_id=run,
                    state_sha256=state,
                    worker_sha256=job["pins"]["observer"],
                    request_sha256=digest(job["internal"]),
                    steps_sha256=digest(self.steps),
                    frames=3,
                    mapping_sha256=digest(["page", i]),
                )
            results.append(row)
        return results[:-1] if self.corrupt == "missing" else results


class Driver(unittest.TestCase):
    def setUp(self):
        self.spec = dict(
            input_sha256=digest([1, 4, 2]),
            decode_steps=1,
            prompt_tokens=3,
            vocab_size=8,
            layer_types=["full_attention"],
            repeats=2,
            weights_sha256=digest("weights"),
        )
        cfg = dict(tp=4, pp=1, dp=1, mtp=0, prefix_cache=0, graph=0, max_model_len=32)
        d = dict(
            num_key_value_heads=4,
            head_dim=2,
            num_attention_heads=8,
            hidden_size=16,
            full_layers=1,
            linear_layers=0,
            num_hidden_layers=1,
        )
        self.case = dict(
            baseline=cfg,
            model=dict(dtype="BF16", structure=d),
            state_probe={k: v for k, v in self.spec.items() if k != "layer_types"},
        )
        self.work = dict(state_probe=self.spec, case_sha256=digest(self.case))
        self.ticket = dict(case=self.case, integration_request=self.work, prompt_ids=[1, 4, 2])

    def observe(self, trial, bad=None):
        common = dict(
            runtime_sha256=digest("runtime"),
            weights_sha256=self.spec["weights_sha256"],
            binding_sha256=None,
            arm="native",
        )
        permit = dict(
            common,
            tp=4,
            pins=driver.rpc.pins(),
            ticket_sha256=digest(self.ticket),
            layout_sha256=digest(driver.shards.make_layout(self.case)),
        )
        self.engine = Engine(trial, bad)
        session = dict(
            common,
            engine=self.engine,
            timeout_s=30,
            request_id="unit" + str(trial),
            fresh=True,
            released=False,
            activation_sha256=digest(["activate", trial]),
            worker_pins={},
        )
        with patch.object(driver.probe, "inspect_workers", self.engine.workers):
            return driver.observe(session, permit, self.ticket)

    def test_driver_order_release_and_replay(self):
        traces, exits = [], []
        ticket = digest(self.ticket)
        for arm in ("native", "adapted"):
            runs = []
            for _ in range(2):
                k = len(exits)
                data = self.observe(k)
                run = dict(run_id=data["run_id"], steps=data.pop("steps"))
                runs.append(run)
                exits.append(
                    dict(
                        observation=data,
                        permit_sha256=digest(["permit", k]),
                        activation_sha256=digest(["active", k]),
                        release_sha256=digest(["release", k]),
                        run_sha256=digest(run),
                    )
                )
            trace = dict(
                schema=driver.contract.PAGED_SCHEMA,
                scope="service",
                arm=arm,
                runtime_sha256=digest("runtime"),
                request_sha256=digest(self.work),
                runs=runs,
                input_sha256=self.spec["input_sha256"],
                weights_sha256=self.spec["weights_sha256"],
                rank_proof_sha256=digest([ticket, exits[-2:]]),
                producer_sha256=digest("fixture"),
            )
            if arm == "adapted":
                trace["binding_sha256"] = digest("binding")
            driver.contract.summarize(trace, self.work, self.case, arm, digest("binding"), set())
            traces.append(trace)
        doc = dict(ticket_sha256=ticket, exits=exits)
        driver.contract.check_ranks(doc, traces, self.case)
        with self.assertRaisesRegex(ValueError, "trace identity"):
            driver.contract.summarize(
                dict(traces[0], scope="offline"), self.work, self.case, "native", None, set()
            )
        for role, value in [
            ("released", False),
            ("scope", "offline"),
            ("frames", 1),
            ("device", "npu:0"),
            ("rank", 0),
            ("steps_sha256", digest("unrelated")),
        ]:
            bad = deepcopy(doc)
            bad["exits"][0]["observation"]["ranks"][2][role] = value
            with self.subTest(role), self.assertRaisesRegex(ValueError, "changed TP"):
                driver.contract.check_ranks(bad, traces, self.case)
            altered = deepcopy(traces)
            altered[0]["rank_proof_sha256"] = digest([ticket, bad["exits"][:2]])
            with self.assertRaisesRegex(ValueError, "TP"):
                driver.contract.check_ranks(bad, altered, self.case)

    def test_controller_cleans_up_on_missing_rank_state_drift_stop_or_release(self):
        for bad in ("disagree", "missing", "prefix", "leak"):
            with self.subTest(bad), self.assertRaises(ValueError):
                self.observe(0, bad)
            self.assertTrue(self.engine.aborted)
            self.assertFalse(self.engine.pending)

    def test_pinned_source_mismatch_fails_before_service(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.py"
            p.write_bytes(b"fixture")
            with patch.object(
                driver.rpc, "SOURCE_PINS", {"test.py": sha256(b"fixture").hexdigest()}
            ):
                self.assertEqual(driver.rpc.audit_sources(td), driver.rpc.pins()["sources"])
                p.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "unreviewed"):
                    driver.rpc.audit_sources(td)

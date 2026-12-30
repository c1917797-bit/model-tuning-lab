"""Reconstruct synchronized worker and frontend evidence in memory only."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from switch_ascend_trace_driver_cases import Engine, driver
from switch_patch_parity_cases import observation

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_ascend_engine as engine
    import switch_ascend_probe_worker as rank
    import switch_ascend_trace_merge as shards
    import switch_ascend_trace_rpc as rpc
    import switch_patch_activation as activation
    from switch_trial import digest


def snapshots(contract, raw, *, seed=1, clock=None, model_path=None):
    """Inject matching 0.30.0 startup, TP, observation and rollback pins into a CPU case."""
    permit = raw["operation"]["permit"]
    sample = digest(permit)
    ticket = contract["ticket"]
    case = ticket["case"]
    cfg = case["baseline"]
    tp = cfg["tp"]
    options = engine.engine_args(
        model_path or "/test/model", cfg, case.get("chunked_prefill", True), tp
    )
    settings = rank.expected_settings(contract["settings"])
    policy = dict(
        graph_mode="NONE",
        kv_cache_memory_bytes=options["kv_cache_memory_bytes"],
        mamba_cache_mode="none",
        scheduled_tokens=cfg["max_num_batched_tokens"],
    )
    pid = 1000 + 100 * seed
    startup = [
        dict(
            where=dict(rank=i, lane=i, replica=0, stage=0, world=tp, device=i),
            pid=pid + i + 1,
            policy=policy,
            settings=settings,
            source=contract["worker_pins"],
        )
        for i in range(tp)
    ]
    process = dict(
        pid=pid,
        observed=dict(settings=options, graph_mode="NONE", policy=policy),
        eos=contract["stop_ids"][0],
        template_sha256=contract["template_sha256"],
        rank_policy_sha256=digest(startup),
    )
    for phase in ("before", "active", "after"):
        rows = []
        for row in startup:
            state = dict(
                **row["where"],
                pid=row["pid"],
                settings=settings,
                policy=policy,
                source=row["source"],
                sample_sha256=sample,
                clock_sha256=clock or digest("worker clock"),
                probe_sha256=contract["pins"]["rank"],
                patch_sha256=permit["patch_sha256"] if phase == "active" else None,
            )
            rows.append(
                deepcopy(
                    dict(
                        state,
                        state_sha256=digest(state),
                        activation_sha256=digest([state, seed, phase]),
                    )
                )
            )
        raw[phase] = rows if phase == "active" else dict(process=deepcopy(process), ranks=rows)
    obs = raw["observation"]
    obs["internal"] = raw["request_id"] + "-0123abcd"
    obs["workers"] = [row["state_sha256"] for row in raw["active"]]
    for i, record in enumerate(obs["ranks"]):
        record.update(state_sha256=obs["workers"][i], request_sha256=digest(obs["internal"]))
    obs["job_sha256"] = digest(
        dict(
            internal=obs["internal"],
            sample=sample,
            workers=obs["workers"],
            layout=shards.make_layout(case),
            pins=permit["pins"],
            prompt_ids=ticket["prompt_ids"],
            spec=ticket["integration_request"]["state_probe"],
            permit=permit,
            patch_sha256=ticket["patch_sha256"],
        )
    )
    return raw


class Activation(unittest.TestCase):
    def setUp(self):
        ids = [1, 4, 2]
        self.cfg = dict(
            tp=4,
            pp=1,
            dp=1,
            graph=0,
            mtp=0,
            prefix_cache=0,
            max_model_len=32,
            batch=4,
            max_num_seqs=4,
            max_num_batched_tokens=16,
            prefill_chunk=16,
            kv_cache_gib=1,
        )
        spec = dict(
            input_sha256=digest(ids),
            prompt_tokens=3,
            weights_sha256=digest("weights"),
            vocab_size=8,
            decode_steps=1,
            repeats=2,
        )
        structure = dict(
            hidden_size=16,
            head_dim=2,
            num_key_value_heads=4,
            num_attention_heads=8,
            num_hidden_layers=1,
            full_layers=1,
            linear_layers=0,
        )
        self.case = dict(
            model=dict(dtype="BF16", structure=structure), baseline=self.cfg, state_probe=spec
        )
        self.ticket = dict(
            schema="switch-patch-state/v1",
            case=self.case,
            prompt_ids=ids,
            integration_request=dict(state_probe=dict(spec, layer_types=["full_attention"])),
            patch_sha256=digest("compute patch"),
        )
        self.contract = dict(
            ticket=self.ticket,
            worker_pins=dict(worker=digest("worker"), runner=digest("runner")),
            settings=dict(self.cfg, chunked_prefill=True),
            template_sha256=digest("template"),
            stop_ids=[1, 2],
            pins=rpc.pins(),
            patch_sha256=self.ticket["patch_sha256"],
            model_path_sha256=digest("/test/model"),
        )

    def example(self, arm="enabled"):
        active = self.ticket["patch_sha256"] if arm == "enabled" else None
        permit = dict(
            arm=arm,
            runtime_sha256=digest(["runtime", arm]),
            tp=4,
            pins=rpc.pins(),
            weights_sha256=self.case["state_probe"]["weights_sha256"],
            patch_sha256=active,
            binding_sha256=active,
            ticket_sha256=digest(self.ticket),
            layout_sha256=digest(shards.make_layout(self.case)),
        )
        obs = observation(self.ticket, 0)
        return snapshots(
            self.contract, dict(operation=dict(permit=permit), request_id="unit", observation=obs)
        )

    def test_paired_eager_evidence_without_local_clock_or_process(self):
        with patch.object(rank, "clock_domain", side_effect=AssertionError):
            for arm in ("disabled", "enabled", "restarted"):
                raw = self.example(arm)
                self.assertEqual(activation.verify(self.contract, raw), digest("worker clock"))
                self.assertEqual(
                    raw["active"][1]["patch_sha256"],
                    self.ticket["patch_sha256"] if arm == "enabled" else None,
                )
            self.case["chunked_prefill"] = self.contract["settings"]["chunked_prefill"] = False
            self.cfg["max_num_batched_tokens"] = self.contract["settings"][
                "max_num_batched_tokens"
            ] = 32
            self.assertEqual(
                activation.verify(self.contract, self.example()), digest("worker clock")
            )

    def test_changed_rank_even_if_its_state_hash_is_rebuilt(self):
        for phase in ("before", "active", "after"):
            for change in (
                dict(pid=6000),
                dict(device=3),
                dict(rank=True),
                dict(lane=2),
                dict(clock_sha256=digest("clock")),
                dict(sample_sha256=digest("other sample")),
                dict(patch_sha256=digest("other")),
                dict(settings={}),
                dict(policy={}),
                dict(source={}),
                dict(probe_sha256=digest("wrong code")),
            ):
                raw = self.example()
                row = (raw[phase] if phase == "active" else raw[phase]["ranks"])[1]
                row.update(change)
                row["state_sha256"] = digest(
                    {k: v for k, v in row.items() if k not in ("state_sha256", "activation_sha256")}
                )
                with self.subTest(phase=phase, change=change), self.assertRaises(ValueError):
                    activation.verify(self.contract, raw)

    def test_driver_job_and_live_workers_rebuild_the_same_private_request(self):
        raw = self.example()
        permit = raw["operation"]["permit"]
        session = dict(
            engine=Engine(11),
            timeout_s=30,
            request_id=raw["request_id"],
            worker_pins=self.contract["worker_pins"],
            fresh=True,
            released=False,
            activation_sha256=digest([digest(permit), raw["active"]]),
            **{k: permit[k] for k in ("arm", "binding_sha256", "runtime_sha256", "weights_sha256")},
        )
        with patch.object(driver.probe, "inspect_workers", return_value=raw["active"]):
            output = driver.observe_patch(session, permit, self.ticket)
        self.assertEqual(output["job_sha256"], raw["observation"]["job_sha256"])
        raw["observation"] = output
        self.assertEqual(activation.verify(self.contract, raw), digest("worker clock"))
        raw["observation"]["workers"] = [r["state_sha256"] for r in raw["before"]["ranks"]]
        for state, row in zip(raw["observation"]["workers"], raw["observation"]["ranks"]):
            row["state_sha256"] = state
        with self.assertRaisesRegex(ValueError, "observed patch job"):
            activation.verify(self.contract, raw)

    def test_permit_request_rollback_and_startup_chain(self):
        for mutate in (
            lambda raw: raw["operation"]["permit"].update(runtime_sha256=digest("other")),
            lambda raw: raw["operation"]["permit"].update(arm="disabled"),
            lambda raw: raw.update(request_id="foreign"),
            lambda raw: raw["observation"].update(job_sha256=digest("wrong job")),
            lambda raw: raw["observation"]["workers"].reverse(),
            lambda raw: raw["observation"]["ranks"][0].update(device="npu:1"),
            lambda raw: raw["active"].pop(),
            lambda raw: raw["active"][0].update(
                activation_sha256=raw["before"]["ranks"][1]["activation_sha256"]
            ),
            lambda raw: raw["after"]["process"].update(pid=7000),
        ):
            raw = self.example()
            mutate(raw)
            with self.assertRaises(ValueError):
                activation.verify(self.contract, raw)
        for model in ("/other/model", "/test/model-copy"):
            raw = snapshots(self.contract, self.example(), model_path=model)
            with self.assertRaisesRegex(ValueError, "different target"):
                activation.verify(self.contract, raw)
        for field in ("eos", "rank_policy_sha256", "template_sha256", "observed"):
            raw = self.example()
            for phase in ("before", "after"):
                raw[phase]["process"][field] = None
            with self.assertRaises(ValueError):
                activation.verify(self.contract, raw)

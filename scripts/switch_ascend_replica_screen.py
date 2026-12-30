"""Screen a reviewed candidate on fresh, separately metered synchronous frontends."""

from contextlib import contextmanager
from copy import deepcopy
import time

import switch_ascend_engine as launch
from switch_ascend_replica_quality import _save, _workers
from switch_ascend_replicas import Replicas
import switch_ascend_screen as screening
from switch_ascend_screen_check import fits
from switch_traffic import distribution
from switch_trial import digest, require
from switch_tuning import bound_sha


def preflight(case, cfg):
    """Match the two collectors' admission bounds without starting a frontend."""
    from switch_ascend_review import target_layout

    target_layout(cfg)
    chunk = case.get("chunked_prefill", True)
    require(
        case.get("target_replicas") is True
        and type(chunk) is bool
        and cfg.get("chunked_prefill", chunk) is chunk
        and type(cfg["dp"]) is int
        and not {
            "arrival_steps",
            "arrival_path",
            "hypic_replay",
            "hypic_replay_sha256",
        }.intersection(case),
        "need opt-in uncached replica screening without rank traces or patch hooks",
    )
    arrival = case.get("traffic") is not None
    loads = case["workloads"]
    require(
        loads
        and all(
            type(w["batch"]) is int
            and 1 <= w["batch"] <= (65536 if arrival else 128)
            and type(w["input_tokens"]) is int
            and w["input_tokens"] > 0
            and type(w["output_tokens"]) is int
            and w["output_tokens"] >= 2
            and w["input_tokens"] + w["output_tokens"] + cfg["mtp"] <= cfg["max_model_len"]
            for w in loads
        ),
        "invalid replica screening shape or context",
    )
    mix = distribution(case)
    require(all(row["cache_hit_rate"] == 0 for row in mix), "unsupported replica cache hits")
    if arrival:
        # A trace's total arrivals are not its number of simultaneous clients.
        clients = cfg.get("concurrency")
        require(
            type(clients) is int
            and 1 <= min(clients, sum(row["concurrency"] for row in mix)) <= 128,
            "invalid replica arrival concurrency",
        )
    require(
        fits(
            cfg,
            chunk,
            [[w] * w["batch"] for w in loads],
            [w["output_tokens"] for w in loads],
        ),
        "insufficient replica screening capacity",
    )


class ScreenReplicas(Replicas):
    """Only a live arrival collector may admit new requests after the first step."""

    def launch(self):
        require(
            type(self.meter.active) is dict and self.meter.active["purpose"] == "screen",
            "need independent screen lease",
        )
        self.lease = digest(self.meter.active)
        self.arrival, self.steps, self._limit = False, 0, 0
        return super().launch()

    def guard(self):
        self.meter.guard()
        self._check_lease()

    def _check_lease(self):
        require(
            digest(self.meter.active) == self.lease
            and self.meter.active["grant_sha256"] == digest(self.meter.grant)
            and self.job["resources"] == self.meter.grant["resources"]
            and all(child.meter is self.meter for child in self.engines),
            "different replica screen lease",
        )

    @contextmanager
    def _operation(self, *, opening=False):
        with super()._operation(opening=opening):
            self._check_lease()
            yield
            self._check_lease()

    def _admission_open(self):
        return self.arrival or super()._admission_open()

    def step(self):
        items = super().step()
        self.steps += 1
        return items


@contextmanager
def session(engine, *, host, arm, settings, sample_sha256):
    """Use one real activation per fixed cohort or complete mixed trace."""
    try:
        preflight(host.case, settings)
        cfg = settings.copy()
        chunk = cfg.pop("chunked_prefill", host.case.get("chunked_prefill", True))
        require(
            isinstance(engine, ScreenReplicas)
            and engine.meter is host.billing
            and host.screen is None
            and bound_sha(sample_sha256)
            and engine.job["release"] == "0.30.0"
            and cfg["dp"] == len(engine.engines)
            and host.count == len(engine.job["resources"])
            and digest(launch.engine_args(engine.job["options"]["model"], cfg, chunk, host.count))
            == digest(engine.job["options"]),
            "unreviewed screen replica layout",
        )
        full = dict(cfg, chunked_prefill=chunk)
        snap, rows = _workers(engine, full, sample_sha256, host.pins, host.timeout)
        service = _save(
            host.audit,
            sample=sample_sha256,
            arm=arm,
            process=snap,
            workers=rows,
            lease_sha256=engine.lease,
        )
        proof = dict(
            sample_id=sample_sha256,
            activation=deepcopy(settings),
            runtime_sha256=host.native,
            rank_proofs={str(row["rank"]): row["local"]["activation_sha256"] for row in rows},
        )
        pin = digest(proof)
        routes = []

        def admitted(req, actual):
            index = engine.routes[req.id]
            require(
                index == len(routes) % cfg["dp"] and engine.internal[actual] == req.id,
                "changed replica screening admission",
            )
            routes.append(
                dict(
                    replica=index,
                    request=req.id,
                    internal=actual,
                    group=req.group,
                    slot=req.slot,
                    input_sha256=digest(req.ids),
                    step=engine.steps,
                    admitted_ns=time.perf_counter_ns(),
                )
            )

        stream = screening.Screen(
            engine,
            case=host.case,
            references=host.references,
            prompts=host.prompts,
            input_pins=host.screen_inputs,
            sample_id=sample_sha256,
            timeout_s=host.timeout,
            admitted=admitted,
        )
        engine.arrival = stream.arrival
        engine._limit = sum(stream.widths) if stream.arrival else max(stream.widths)
        with stream as host.screen:
            yield proof
        expected = {key for key in stream.entries if stream.arrival or key[0] == stream.group}
        require(
            expected
            and expected == stream.completed == stream.used
            and not stream.active
            and len(expected) == len(routes) == len(engine.routes)
            and digest(proof) == pin,
            "incomplete replica screen or changed activation",
        )
        engine.finish_group()
        _, after = _workers(engine, full, sample_sha256, host.pins, host.timeout)
        require(
            [w["local"]["state_sha256"] for w in rows]
            == [w["local"]["state_sha256"] for w in after],
            "replica screen worker changed",
        )
    finally:
        host.screen = None
        clean = not engine.closed and engine.close()
    engine.guard()
    require(
        clean
        and engine.release_status == [True] * cfg["dp"]
        and all(child.proc.exitcode == 0 for child in engine.engines),
        "replica screen engine not released",
    )
    _save(
        host.audit,
        sample=sample_sha256,
        service_sha256=service,
        lease_sha256=engine.lease,
        workers=after,
        routes=routes,
        arrival=stream.arrival,
        steps=engine.steps,
        exits=[dict(pid=e.proc.pid, exitcode=e.proc.exitcode) for e in engine.engines],
    )
    proof["released"] = True

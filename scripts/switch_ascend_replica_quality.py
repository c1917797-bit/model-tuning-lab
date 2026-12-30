"""Private quality sessions for reviewed, unpatched multi-frontend layouts."""

from contextlib import contextmanager
import time

import switch_ascend_engine as launch
import switch_ascend_probe as probe
from switch_ascend_replicas import Replicas
from switch_rewrite_preflight import settings as settings_pin
from switch_rewrite_vllm import _ids, _observe
from switch_trial import digest, require
from switch_tuning import bound_sha


def _save(audit, **record):
    pin = digest(record)
    require(audit(record) == pin == digest(record), "unverified replica original")
    return pin


class QualityReplicas(Replicas):
    """The evaluation protocol submits up to 32 at once, independently of fixed timing."""

    _limit = 32

    def launch(self):
        require(
            type(self.meter.active) is dict and self.meter.active["purpose"] == "quality",
            "need independent quality lease",
        )
        self.lease = digest(self.meter.active)
        self.offset = 0
        return super().launch()

    def guard(self):
        self.meter.guard()
        require(
            digest(self.meter.active) == self.lease
            and self.job["resources"] == self.meter.grant["resources"]
            and all(child.meter is self.meter for child in self.engines),
            "different replica quality lease",
        )

    def _route(self):
        # Even a series of short final batches must not reuse just the first replica.
        return (self.offset + len(self.routes)) % len(self.engines)


def _workers(engine, cfg, sample, worker_pins, timeout):
    engine.guard()
    snap = engine.verify()
    stride = cfg["tp"] * cfg["pp"]
    expected = {
        k: cfg[k]
        for k in (
            "tp",
            "pp",
            "max_num_seqs",
            "max_num_batched_tokens",
            "max_model_len",
            "prefix_cache",
            "mtp",
            "chunked_prefill",
        )
    }
    expected["dp"] = 1
    workers, seen = [], set()
    pids = {r["pid"] for r in snap["engines"]}
    for index, child in enumerate(engine.engines):
        part = child.job["partition"]
        rows = probe.inspect_workers(
            child, sample_sha256=sample, worker_pins=worker_pins, timeout_s=timeout
        )
        require(
            index == part["replica"]
            and len(rows) == stride
            and {r["device"] for r in rows} == set(range(stride)),
            "incomplete replica ranks",
        )
        for rank, row in enumerate(rows):
            pid, pin = row["pid"], row["activation_sha256"]
            require(
                type(pid) is int
                and pid > 0
                and pid not in pids
                and pin not in seen
                and type(row["device"]) is int
                and row["rank"] == rank
                and row["replica"] == 0
                and row["patch_sha256"] is None
                and digest(row["settings"]) == digest(expected),
                "aliased or changed quality worker",
            )
            pids.add(pid)
            seen.add(pin)
            workers.append(
                dict(
                    replica=index,
                    rank=index * stride + rank,
                    frontend_pid=child.proc.pid,
                    physical=part["resources"][row["device"]],
                    local=row,
                )
            )
    return snap, workers


class _Requests:
    """Let the normal quality collector own sampling, prompt and cumulative checks."""

    def __init__(self, base, audit, sample):
        self.base, self.audit, self.sample = base, audit, sample
        self.groups, self.rows = [], {}
        self.counts = [0] * len(base.engines)

    def add_request(self, rid, prompt, params):
        base = self.base
        base.guard()
        ids = _ids(prompt["prompt_token_ids"])
        internal = base.add_request(rid, prompt, params)
        index = base.routes[rid]
        require(
            index == (base.offset + len(self.rows)) % len(self.counts) and rid not in self.rows,
            "changed quality admission",
        )
        self.rows[rid] = dict(
            replica=index, request=rid, internal=internal, input_sha256=digest(ids)
        )
        return internal

    def step(self):
        self.base.guard()
        items = self.base.step()
        for item in items:
            row = self.rows[item.request_id]
            require(
                self.base.routes[item.request_id] == row["replica"]
                and digest(_ids(item.prompt_token_ids)) == row["input_sha256"]
                and len(item.outputs) == 1
                and "output_sha256" not in row,
                "changed replica quality output",
            )
            if item.finished:
                row["output_sha256"] = digest(_ids(item.outputs[0].token_ids))
                self.counts[row["replica"]] += 1
        return items

    def abort_request(self, rid):
        self.base.abort_request(rid)

    def has_unfinished_requests(self):
        base = self.base
        base.guard()
        busy = base.has_unfinished_requests()
        if not busy and self.rows:
            require(
                self.rows.keys() == base.routes.keys()
                and all("output_sha256" in row for row in self.rows.values()),
                "incomplete replica quality group",
            )
            # No fixed-batch rank recorder or timing claim belongs to this session.
            pin = _save(
                self.audit,
                sample=self.sample,
                lease_sha256=base.lease,
                group=len(self.groups),
                first=base.offset,
                routes=list(self.rows.values()),
            )
            base.finish_group()
            base.offset += len(self.rows)
            self.rows.clear()
            self.groups.append(pin)
        return busy


def _canary(base, audit, sample, timeout):
    stream = _Requests(base, audit, sample)
    ids = _ids(base.encode("1", add_special_tokens=False))
    stops = _ids(base.stop_ids)
    deadline = time.monotonic() + timeout
    for i in range(len(base.engines)):
        params = base.sampling_factory(n=1, temperature=0.0, seed=0, max_tokens=1)
        stream.add_request(digest([sample, i]), {"prompt_token_ids": list(ids)}, params)
    output = set()
    while stream.has_unfinished_requests():
        # A PP queue can accept the work and deliver no tokens on the first step.
        if time.monotonic() >= deadline:
            raise TimeoutError("replica canary deadline")
        for item in stream.step():
            tokens, _, reason, _ = _observe(item, ids, (), 1, stops, speculative=False)
            require(reason is not None, "unfinished replica canary")
            output.add(tokens)
    require(
        time.monotonic() < deadline
        and set(stream.counts) == {1}
        and len(output) == len(stream.groups) == 1,
        "missing or divergent replica canary",
    )
    return _save(audit, sample=sample, ids=ids, output=output.pop(), group_sha256=stream.groups[0])


@contextmanager
def session(
    engine,
    *,
    name,
    arm,
    binding,
    settings,
    sample_sha256,
    start_ns,
    meter,
    audit,
    worker_pins,
    timeout_s,
    patch=None,
    patch_sha256=None,
):
    """Assume ownership immediately. A partial exit cannot emit a release certificate."""
    try:
        cfg = settings.copy()
        chunk = cfg.pop("chunked_prefill")
        count = len(meter.grant["resources"])
        require(
            isinstance(engine, QualityReplicas)
            and engine.meter is meter
            and name in ("old_best", "new_optimized")
            and patch is None
            and patch_sha256 is None
            and bound_sha(sample_sha256)
            and engine.job["release"] == "0.30.0"
            and cfg["prefix_cache"] == 0
            and count == arm["devices"] == binding["devices"]
            and arm["hardware_sha256"] == meter.grant["hardware_sha256"]
            and binding["settings_sha256"] == settings_pin(cfg, chunk)
            and binding["arm_sha256"] == digest(arm)
            and binding["clock_sha256"] == meter.clock_sha256
            and binding["generation"]["concurrency"] == engine._limit
            and binding["mtp"] == cfg["mtp"]
            and cfg["dp"] == len(engine.engines) > 1
            and cfg["dp"] <= engine._limit
            and digest(launch.engine_args(engine.job["options"]["model"], cfg, chunk, count))
            == digest(engine.job["options"]),
            "unreviewed replica quality layout or patch",
        )
        snap, rows = _workers(engine, settings, sample_sha256, worker_pins, timeout_s)
        require(binding["template_sha256"] == snap["template_sha256"], "quality template drift")
        canary = _canary(engine, audit, sample_sha256, timeout_s)
        service = _save(
            audit,
            sample=sample_sha256,
            arm=name,
            process=snap,
            workers=rows,
            binding=binding,
            lease_sha256=engine.lease,
            canary_sha256=canary,
        )
        active = dict(
            binding,
            fresh=True,
            released=False,
            start_ns=start_ns,
            service_sha256=service,
            lease_sha256=engine.lease,
            canary_sha256=canary,
            rank_proofs=[r["local"]["activation_sha256"] for r in rows],
        )
        stream = _Requests(engine, audit, sample_sha256)
        yield active, stream, engine.sampling_factory, engine, engine.stop_ids
        require(
            not stream.has_unfinished_requests() and all(stream.counts) and not stream.rows,
            "incomplete quality replica coverage",
        )
        _, after = _workers(engine, settings, sample_sha256, worker_pins, timeout_s)
        require(
            [w["local"]["state_sha256"] for w in rows]
            == [w["local"]["state_sha256"] for w in after],
            "replica quality worker changed",
        )
    finally:
        clean = not engine.closed and engine.close()
    end = time.perf_counter_ns()
    engine.guard()
    require(
        clean
        and engine.release_status == [True] * cfg["dp"]
        and all(child.proc.exitcode == 0 for child in engine.engines),
        "replica quality engine not released",
    )
    active.update(
        released=True,
        end_ns=end,
        release_sha256=_save(
            audit,
            service_sha256=service,
            lease_sha256=engine.lease,
            workers=after,
            groups=stream.groups,
            counts=stream.counts,
            exit_ns=end,
            exits=[dict(pid=e.proc.pid, exitcode=e.proc.exitcode) for e in engine.engines],
        ),
    )

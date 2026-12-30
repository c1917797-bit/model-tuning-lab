"""Reprofile uncached, synchronous frontends under a single reviewed allocation."""

import switch_ascend_profile as profile
import switch_profile_chunks as chunks
from switch_ascend_replica_quality import _workers
from switch_ascend_replicas import Replicas
from switch_trial import digest, require


def validate(settings, prompts):
    """Every frontend must actually run each step. No idle or pipelined placeholder rows."""
    dp = settings["dp"]
    require(
        type(dp) is int
        and 1 < dp <= len(prompts)
        and settings["pp"] == 1
        and settings["mtp"] == 0
        and settings["prefix_cache"] == 0,
        "replica profiling needs PP=1, MTP=0, no cache and at least one request per replica",
    )
    if chunks.build(list(map(len, prompts)), settings):
        return
    for replica in range(dp):
        rows = prompts[replica::dp]
        require(
            len(rows) <= settings["max_num_seqs"]
            and sum(map(len, rows)) <= settings["max_num_batched_tokens"]
            and all(
                1 < len(row) <= settings["max_model_len"] - 129
                and (
                    not settings.get("chunked_prefill", True)
                    or len(row) <= settings["prefill_chunk"]
                )
                for row in rows
            ),
            "replica cannot fit the unchunked profiling step",
        )


class ProfileReplicas(Replicas):
    """The measured group is bounded by the validated per-frontend scheduler limits."""

    def launch(self):
        require(
            type(self.meter.active) is dict and self.meter.active["purpose"] == "reprofile",
            "need independent reprofile lease",
        )
        self.lease = digest(self.meter.active)
        opts = self.job["options"]
        require(
            opts["pipeline_parallel_size"] == 1 and opts["speculative_config"] is None,
            "no delayed pipeline or speculative profile windows",
        )
        self._limit = opts["data_parallel_size"] * opts["max_num_seqs"]
        return super().launch()

    def guard(self):
        self.meter.guard()
        require(
            digest(self.meter.active) == self.lease
            and self.job["resources"] == self.meter.grant["resources"]
            and all(child.meter is self.meter for child in self.engines),
            "different replica profiling lease",
        )


class Session(profile.Session):
    """Keep local rank identities on the worker RPC and global ranks in the collector."""

    def launch(self):
        require(self.bind_layout, "replica profiling requires a paired layout")
        validate(self.settings, self.prompts)
        super().launch()

    def state(self):
        require(isinstance(self.engine, ProfileReplicas), "expected owned profile replicas")
        self.engine.guard()
        return super().state()

    def _inspect_ranks(self, action):
        cfg = dict(self.settings, chunked_prefill=self.settings.get("chunked_prefill", True))
        _, rows = _workers(
            self.engine, cfg, digest(self.active), self.worker_pins, self._timeout(action)
        )
        require(len(rows) == self.count, "missing replica profiling ranks")
        return rows

    def local_rank(self, rank):
        return rank % self.settings["tp"]

    def _arguments(self, replica, action, args):
        tp, dp = self.settings["tp"], self.settings["dp"]
        if action == "install":
            (binding,) = args
            local = dict(
                binding,
                world=tp,
                settings=dict(self.settings, dp=1),
                prompts=binding["prompts"][replica::dp],
                inputs_sha256=digest(binding["prompts"][replica::dp]),
                replica=replica,
                parent_sha256=digest(binding),
                lease_sha256=self.allocation["lease_sha256"],
                workers_sha256=digest(self.identities[replica * tp : (replica + 1) * tp]),
            )
            if self.chunk_plan:
                local["lengths"] = binding["lengths"][replica::dp]
            return (local,)
        if action == "arm":
            phase, index, inputs = args
            group = {
                k: v
                for k, v in inputs.items()
                if self.engine.routes[self.engine.internal[k]] == replica
            }
            require(
                list(group.values()) == self.active["prompts"][replica::dp],
                "profiling group changed frontend or order",
            )
            return phase, index, group
        return args

    def _project(self, replica, local, row):
        rank = replica * self.settings["tp"] + local
        if row is not None:
            worker = self.identities[rank]
            require(
                row["rank"] == local
                and row["run_id"] == self.run
                and row.get("device", worker["local"]["device"]) == worker["local"]["device"],
                "local profiling rank or device changed",
            )
            row = dict(row, rank=rank)
            if "replica" in row:
                require(row["replica"] == 0, "nested profiling replica")
                row["replica"] = replica
            else:
                row.update(
                    local_rank=local,
                    replica=replica,
                    physical=worker["physical"],
                    worker_sha256=worker["local"]["state_sha256"],
                )
        return rank, row

    def command(self, action, *args, rank=None):
        if action == "install":
            self.identities = self._inspect_ranks(action)
        tp = self.settings["tp"]
        result, errors = {}, []
        for i, child in enumerate(self.engine.engines):
            if rank is not None and i != rank // tp:
                continue
            try:
                if action not in ("release", "stop_capture", "cleanup"):
                    self.engine.guard()
                rows = profile._command(
                    child,
                    self.run,
                    tp,
                    None if rank is None else self.local_rank(rank),
                    action,
                    self._arguments(i, action, args),
                    self._timeout(action),
                )
                result.update(self._project(i, k, v) for k, v in rows.items())
            except BaseException as exc:
                if action != "cleanup":
                    raise
                errors.append(exc)
        if errors:
            raise errors[0]
        if action == "cleanup" and hasattr(self, "identities"):
            require(
                [r["local"]["state_sha256"] for r in self._inspect_ranks(action)]
                == [r["local"]["state_sha256"] for r in self.identities],
                "profiling hooks not restored on the same workers",
            )
        return result

    def step(self, run_id, phase, index):
        if phase == "prefill" and (not self.chunk_plan or index == self.chunk_plan["warmup"]):
            # Only after the last warmup read_window from every worker.
            self.engine.finish_group()
        super().step(run_id, phase, index)

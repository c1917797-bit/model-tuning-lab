"""Trusted local Ascend runtime for the model switch cycle. No auto-discovery of grants."""

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import os
import sys
import time
import uuid

import switch_ascend_delivery as delivery
import switch_ascend_engine as launch
import switch_ascend_probe as probe
import switch_ascend_replica_probe as replica_probe
import switch_ascend_replica_profile as replica_profile
import switch_ascend_replica_quality as replica_quality
import switch_ascend_replica_screen as replica_screen
from switch_ascend_replicas import Replicas
import switch_ascend_profile as profile
import switch_ascend_profile_batch as batch
import switch_profile_chunks as chunks
import switch_ascend_quality_dispatch as public_dispatch
import switch_concurrent_dispatch as concurrent_dispatch
import switch_ascend_screen as screening
from switch_ascend_settlement import Settlement
import switch_cycle
import switch_cycle_engine as cycle
import switch_large_dispatch as dispatch
import switch_rewrite_preflight as prep
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


def identity(image, archive_sha256, patch_sha256=None):
    """Build the runtime ID before issuing any reviewed candidate or reservation."""
    require(
        bound_sha(archive_sha256) and (patch_sha256 is None or bound_sha(patch_sha256)),
        "missing package binding",
    )
    return digest(
        dict(
            schema="switch-ascend-runtime/v1",
            image=image,
            archive_sha256=archive_sha256,
            patch_sha256=patch_sha256,
            scripts={
                name: script_id("switch_ascend_" + name + ".py")
                for name in (
                    "engine",
                    "host",
                    "inventory",
                    "probe",
                    "replica_probe",
                    "replica_profile",
                    "replica_quality",
                    "replica_screen",
                    "replicas",
                    "pipeline",
                    "profile",
                    "profile_batch",
                    "screen",
                    "cohort_source",
                    "context",
                    "context_inputs",
                    "quality_dispatch",
                    "quality_queue",
                    "settlement",
                    "baseline",
                    "profile_settlement",
                    "recovery",
                    "resume",
                    "lease",
                    "templates",
                )
            },
        )
    )


def candidate_identity(image, archive_sha256, config, chunked, patch_sha256=None):
    """Bind the effective treatment even for a configuration-only candidate."""
    require(type(chunked) is bool and type(config) is dict, "ambiguous candidate settings")
    require(config.get("chunked_prefill", chunked) == chunked, "chunking drift")
    return digest(
        dict(
            schema="switch-ascend-candidate/v1",
            runtime_sha256=identity(image, archive_sha256, patch_sha256),
            settings=dict(config, chunked_prefill=chunked),
        )
    )


def _snapshot(path):
    values = {}
    for p in path.iterdir():
        if p.suffix not in (".safetensors", ".json", ".jinja", ".txt", ".model"):
            continue
        if p.name.startswith("."):
            continue
        state = p.lstat()
        require(p.is_file() and not p.is_symlink(), "linked model input")
        values[p.name] = (
            state.st_dev,
            state.st_ino,
            state.st_size,
            state.st_mtime_ns,
            state.st_ctime_ns,
        )
    require(
        "config.json" in values
        and "tokenizer.json" in values
        and any(x.endswith(".safetensors") for x in values),
        "incomplete local model",
    )
    return digest(values)


def _mapping(physical, visible, grant):
    return len(launch.mapped_devices(physical, visible, grant["resources"]))


def _controls(cfg):
    raw = cfg.copy()
    chunk = raw.pop("chunked_prefill", True)
    return raw, chunk


def _profile_capacity(prompts, cfg, chunk, *, vocab_size=None, bind_layout=False):
    """Only allocation-bound profiling can check and replay multi-step schedules."""
    plan = None
    if bind_layout and prompts:
        plan = chunks.build(list(map(len, prompts)), dict(cfg, chunked_prefill=chunk))
    require(
        prompts
        and len(prompts) <= cfg["dp"] * cfg["max_num_seqs"]
        and (
            plan is not None or sum(map(len, prompts)) <= cfg["dp"] * cfg["max_num_batched_tokens"]
        )
        and all(
            1 < len(ids)
            and (plan is not None or len(ids) <= cfg["max_num_batched_tokens"])
            and len(ids) + 129 <= cfg["max_model_len"]
            and (not chunk or plan is not None or len(ids) <= cfg["prefill_chunk"])
            and all(
                type(i) is int and i >= 0 and (vocab_size is None or i < vocab_size) for i in ids
            )
            for ids in prompts
        ),
        "profile inputs cannot fit one prefill step and the decode window",
    )
    if cfg["dp"] > 1:
        replica_profile.validate(dict(cfg, chunked_prefill=chunk), prompts)


def _ranks(rows, settings, count):
    expected = digest(probe.expected_settings(settings))
    require(
        len(rows) == count
        and {r["device"] for r in rows} == set(range(count))
        and all(r["world"] == count and digest(r["settings"]) == expected for r in rows),
        "rank topology or scheduler drift",
    )
    return [r["activation_sha256"] for r in rows]


def _launch(
    meter, *, root, options, image, physical, visible, stops, timeout, coordinated_dp=False
):
    """Only for a caller that already acquired and audited a private physical lease."""
    grant = meter.grant
    meter.guard()
    require(
        meter.active
        and options["model"] == options["tokenizer"] == str(root)
        and _mapping(physical, visible, grant) == len(grant["resources"]),
        "unbound private launch",
    )
    job = dict(
        options=options,
        resources=grant["resources"],
        physical=physical,
        visible=visible,
        scope=grant["scope"],
        expires_unix_ns=grant["expires_unix_ns"],
        shutdown_s=min(30, timeout),
        image=image,
        release=image["versions"]["vllm_ascend"],
        stops=stops,
    )
    require(type(coordinated_dp) is bool, "ambiguous replica switch")
    if coordinated_dp:
        require(
            job["release"] == "0.30.0"
            and options["data_parallel_size"] > 1
            and not launch.sync_issues(dict(options, data_parallel_size=1)),
            "unsupported coordinated fixed engine",
        )
        if isinstance(meter.active, dict):
            kind = meter.active.get("purpose")
            if kind == "quality":
                return replica_quality.QualityReplicas(meter, job, timeout).launch()
            if kind == "screen":
                return replica_screen.ScreenReplicas(meter, job, timeout).launch()
            if kind == "reprofile":
                return replica_profile.ProfileReplicas(meter, job, timeout).launch()
        return Replicas(meter, job, timeout).launch()
    return launch.Engine(meter, job, timeout).launch()


class FixedSession:
    """Expose the actual launch, active workers, stream and exit to switch_rank_runtime."""

    def __init__(self, host, name, sample):
        self.host, self.name, self.sample = host, name, sample
        self.arm = deepcopy(host.plan["arms"][name])
        case, self.config = prep._layout(host.plan["preflight"]["profiles"], name)
        self.chunk = case.get("chunked_prefill", True)
        require(not self.config["prefix_cache"], "prefix caching forbidden in the fixed comparison")
        self.base = self.owner = None

    def launch(self):
        host = self.host
        self.base = host.start(self.name, self.config, self.chunk)
        coordinated = isinstance(self.base, Replicas)
        require(coordinated == (self.config["dp"] > 1), "different fixed replica mode")
        module = replica_probe if coordinated else probe
        self.owner = module.attach(
            self.base,
            sample_sha256=self.sample,
            arm=self.arm,
            config=self.config,
            chunked_prefill=self.chunk,
            worker_pins=host.pins,
            timeout_s=host.timeout,
            patch=host.patch if self.name == "new_optimized" else None,
        )
        require(
            {r["where"]["device"] for r in self.owner.metadata} == set(range(host.count)),
            "unknown engine device map",
        )
        host.audit(dict(rank_activation=self.owner.metadata, process=self.base.ready))
        if coordinated:
            require(self.sample not in host.replica_evidence, "repeated replica activation")
            host.replica_evidence[self.sample] = deepcopy(self.owner.evidence)
            self.replica_evidence = host.replica_evidence
            host.audit(dict(replica_binding=self.owner.evidence))
        self.engine = self.owner.engine
        self.sampling_factory = self.base.sampling_factory
        self.encode, self.stop_ids = self.base.encode, self.base.stop_ids

    def workers(self):
        return self.owner.workers() if self.owner else []

    def state(self):
        self.base.verify()
        return dict(
            arm=deepcopy(self.arm),
            config=deepcopy(self.config),
            chunked_prefill=self.chunk,
            sample_sha256=self.sample,
            measurement_purpose="benchmark",
            quiescent=not self.base.has_unfinished_requests(),
            released=False,
            prefix_cache=False,
            profiling=False,
            apply_chat_template=False,
            add_special_tokens=False,
        )

    def release(self):
        ok = False
        try:
            if self.owner:
                self.owner.close()
        finally:
            if self.base:
                ok = self.base.close()
        require(ok, "fixed engine not released")
        return dict(sample_sha256=self.sample, released=True, quiescent=True)


def _replica_arm(inputs, image, package_sha256, enabled, old_original):
    """Re-open the winning pair before funding a cross-model run, never for a source study."""
    case, review = inputs["case"], inputs["review"]
    old = review.get("old", {})
    require(
        type(enabled) is bool
        and digest(review) == inputs["review_sha256"]
        and not ("coordinated_dp" in case and "coordinated_dp" in old),
        "ambiguous or changed replica review",
    )
    if not enabled:
        require(
            old_original is None and "coordinated_dp" not in case and "coordinated_dp" not in old,
            "replica review requires explicit opt-in",
        )
        return None
    require(image["versions"]["vllm_ascend"] == "0.30.0", "unsupported replica release")
    if "control_study" in case:
        from switch_ascend_control_cost import PURPOSE

        require(
            case["control_study"] == PURPOSE
            and case.get("coordinated_dp") is True
            and case["model"]["architecture"] == "qwen3_5"
            and not old
            and old_original is None,
            "unreviewed multi-frontend source study",
        )
        return "new_optimized"
    from switch_ascend_incumbent import verify_incumbent
    from switch_ascend_review import coordinated_old

    require(
        old_original is not None and "coordinated_dp" not in case and coordinated_old(old, image),
        "missing winning old model or replica configuration",
    )
    verify_incumbent(
        old_original,
        expected_sha256=review["old_best"]["evidence_sha256"],
        old=old,
        case=case,
        image=image,
        archive_sha256=package_sha256,
        hardware_sha256=review["hardware_sha256"],
    )
    return "old_best"


class Runtime:
    def __init__(
        self,
        folder,
        *,
        inputs,
        meter,
        image,
        package_sha256,
        profiles=None,
        references,
        prompts,
        timeout_s,
        patch=None,
        patch_sha256=None,
        event_reader=None,
        coordinated_dp=False,
        target_replicas=False,
        old_original=None,
        concurrent=None,
    ):
        require(
            meter.grant["scope"] == "ascend"
            and callable(meter.approve)
            and meter.grant["review_sha256"] == inputs["review_sha256"]
            and meter.grant["hardware_sha256"] == inputs["review"]["hardware_sha256"]
            and (patch is None) == (patch_sha256 is None)
            and (not patch or callable(patch)),
            "unapproved runtime or patch",
        )
        self.billing = meter
        self.concurrent = concurrent_dispatch.options(concurrent)
        self.concurrent_head_sha256 = None
        self.inputs = deepcopy(inputs)
        self.audit_root = Path(folder)
        self.audit_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(
            not self.audit_root.is_symlink() and (self.audit_root.stat().st_mode & 0o077) == 0,
            "audit path must be private",
        )
        meter.audit_root = self.audit_root
        self.physical = os.getenv("ASCEND_VISIBLE_DEVICES")
        self.visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
        self.count = _mapping(self.physical, self.visible, meter.grant)
        self.timeout = timeout_s
        self.image = deepcopy(image)
        self.pins = image["worker_pins"]
        self.patch, self.patch_pin = patch, patch_sha256
        self.patch_states = {}
        self.verified_patches = {}
        self.references, self.prompts, self.profiles = deepcopy((references, prompts, profiles))
        self.profile_inputs_sha256 = self.profile_plan = None
        self.event_reader = event_reader
        self.native = identity(image, package_sha256)
        self.package_sha256 = package_sha256
        self.roots = {k: Path(inputs[k]).absolute() for k in ("source", "target")}
        self.snapshots = {k: _snapshot(r) for k, r in self.roots.items()}
        self.screen = self.plan = None
        self.authorize, self.register = meter.authorize, meter.register
        self.after_baseline = meter.after_baseline
        self.recover_baseline = meter.recover_baseline
        self.failed_reprofile = meter.failed_reprofile
        self.recover_paired_reprofile = meter.recover_paired_reprofile
        self.settle, self.settle_reprofile = (
            meter.settle,
            meter.settle_reprofile,
        )
        self.case = self.inputs["case"]
        from switch_ascend_review import target_mode

        require(
            target_mode(self.case, self.image, self.patch_pin) is target_replicas,
            "target replica approval and runtime switch differ",
        )
        self.target_replicas = target_replicas
        self.trial = None
        self.replica_arm = _replica_arm(
            self.inputs, self.image, package_sha256, coordinated_dp, old_original
        )
        self.coordinated_dp = coordinated_dp
        self.replica_evidence = {}
        self.arms = {}
        self.stops = {}

    def _prepare_profiles(self, configs, metadata):
        args = (self.roots["target"], self.case, self.references, self.prompts, metadata)
        if self.profiles is None or batch.PIN in self.case or self.target_replicas:
            self.screen_inputs, encoded = screening.profile_inputs(*args)
            self.profile_plan, self.profiles = batch.resolve(
                self.case, self.references, encoded, configs, self.profiles
            )
        else:
            # Independent, single-frontend diagnostics predating the calibrated batch.
            self.screen_inputs = screening.preflight(*args)
        for config in configs:
            cfg, chunk = _controls(config)
            _profile_capacity(
                self.profiles,
                cfg,
                chunk,
                vocab_size=metadata["vocab_size"],
                bind_layout=self.target_replicas,
            )
        self.profile_inputs_sha256 = digest(self.profiles)
        self.screen_inputs_sha256 = digest(self.screen_inputs)
        if self.profile_plan is not None:
            pin = digest(self.profile_plan)
            cycle._record(self.audit_root / (pin + ".json"), self.profile_plan)

    def prepare(self):
        # Admissions recompute shard, tokenizer, layout and case identities before any launch.
        if self.quality_request:
            import switch_ascend_public_quality as public

            public.check_environment(self.quality_request, self.roots, self.image)
        data = dispatch.prepare(
            **{k: v for k, v in self.inputs.items() if k != "screen_integration"}
        )
        configs, metadata = [], None
        for entry in data["reserves"]["entries"]:
            self.bind_plan(entry["plan"], self.patch_pin)
            current = self.plan["preflight"]["tokens"]["new"]
            require(metadata is None or current == metadata, "different target token metadata")
            metadata = current
            for name in ("new_native", "new_optimized"):
                case, cfg = prep._layout(self.plan["preflight"]["profiles"], name)
                configs.append(dict(cfg, chunked_prefill=case.get("chunked_prefill", True)))
                if self.target_replicas and cfg["dp"] > 1:
                    replica_screen.preflight(
                        self.case, dict(cfg, chunked_prefill=case.get("chunked_prefill", True))
                    )
            screening.cache_pair(self.case, *configs[-2:])
        require(configs and metadata is not None, "missing profile configurations")
        self._prepare_profiles(configs, metadata)
        self.quality_plans = {}
        if self.quality_request:
            import switch_ascend_context as context

            entries = data["reserves"]["entries"]
            reports = context.inspect_entries(
                entries,
                self.quality_request,
                roots=self.roots,
                sandbox=self.sandbox,
                timeout_s=self.quality_timeout,
            )
            for entry, report in zip(entries, reports):
                key = digest(entry["plan"])
                require(
                    report["plan_sha256"] == key
                    and key not in self.quality_plans
                    and report["price_sha256"] == digest(entry["price"]),
                    "ambiguous public quality price",
                )
                pin = digest(report)
                cycle._record(self.audit_root / (pin + ".json"), report)
                self.quality_plans[key] = dict(
                    preflight_sha256=pin,
                    **{
                        k: report[k]
                        for k in (
                            "status",
                            "reasons",
                            "feasible",
                            "pending",
                            "request_sha256",
                            "required_context",
                            "required_timeout_s",
                            "timeout_s",
                            "estimated_wall_ns",
                            "estimated_card_ns",
                        )
                    },
                )
            require(len(self.quality_plans) == len(entries), "missing quality preflight")
        self.plan = None
        return self.billing.allocation_for(data["reserves"])

    def bind_plan(self, plan, patch):
        profiles = plan["preflight"]["profiles"]
        require(
            (self.replica_arm is not None) is self.coordinated_dp
            and profiles["new"].get("target_replicas", False) is self.target_replicas
            and profiles["new"].get("coordinated_dp", False)
            is (self.replica_arm == "new_optimized")
            and profiles["old"].get("coordinated_dp", False) is (self.replica_arm == "old_best"),
            "replica control approval changed",
        )
        if self.replica_arm == "old_best":
            old = self.inputs["review"]["old"]
            require(
                digest(self.inputs["review"]) == self.billing.grant["review_sha256"]
                and digest(old) == digest(profiles["old"])
                and digest(old["baseline"]) == digest(profiles["configs"]["old_best"]),
                "different winning source profile",
            )
        require(
            patch == self.patch_pin
            and plan["scope"] == "offline_engine"
            and plan["preflight"]["engine_inputs_checked"] is True,
            "unreviewed job",
        )
        for name, role in prep.ROLES.items():
            side = prep.SIDES[role]
            arm = plan["arms"][name]
            ref = self.case["checkpoints"][side]
            case, cfg = prep._layout(plan["preflight"]["profiles"], name)
            chunk = case.get("chunked_prefill", True)
            pin = self.native
            if name == "new_optimized":
                pin = candidate_identity(self.image, self.package_sha256, cfg, chunk, patch)
            require(
                arm["model_sha256"] == ref["weights_sha256"]
                and arm["tokenizer_sha256"] == ref["tokenizer_bundle_sha256"]
                and arm["hardware_sha256"] == self.billing.grant["hardware_sha256"]
                and arm["devices"] == self.count
                and arm["runtime_sha256"] == pin,
                "model, tokenizer or runtime identity drift",
            )
            opts = launch.engine_args(self.roots[side], cfg, chunk, self.count)
            if self.target_replicas and name == "new_optimized":
                self._reviewed(cfg, chunk)
            require(
                (cfg["dp"] > 1)
                is (
                    name == self.replica_arm
                    or self.target_replicas
                    and name == "new_optimized"
                    and cfg["dp"] > 1
                )
                and not cfg["prefix_cache"]
                and not launch.sync_issues(dict(opts, data_parallel_size=1)),
                "incompatible fixed engine or replica role",
            )
            stop = json.loads((self.roots[side] / "generation_config.json").read_bytes())[
                "eos_token_id"
            ]
            ids = stop if type(stop) is list else [stop]
            require(
                ids
                and len(ids) == len(set(ids))
                and all(type(t) is int and t >= 0 for t in ids)
                and arm.get("stop_contract", {}).get("stop_ids", ids) == ids,
                "stop contract changed",
            )
            service = profiles["new"].get("concurrent_validation")
            if service is not None and "stop_ids" in service:
                require(
                    digest(service["stop_ids"][role]) == digest(ids),
                    "fixed and service generation stop IDs differ",
                )
            self.stops[name] = ids
            self.arms[name] = deepcopy(arm)
        self.plan = deepcopy(plan)
        self.plan_pin = digest(self.plan)

    def admit_patch(self, plan, patch):
        from switch_patch_evidence import admit

        key = plan["arms"]["new_optimized"]["runtime_sha256"]
        require(
            patch == self.patch_pin and callable(self.patch) and key in self.patch_states,
            "need independent evidence for each patch configuration",
        )
        profile, cfg = prep._layout(plan["preflight"]["profiles"], "new_optimized")
        summary = admit(
            self.patch_states[key],
            parent=self.billing,
            target=self.roots["target"],
            case=self.case,
            config=cfg,
            chunked_prefill=profile.get("chunked_prefill", True),
            patch_sha256=patch,
            image=self.image,
            archive_sha256=self.package_sha256,
            physical=self.physical,
            visible=self.visible,
        )
        require(
            summary["runtime_sha256"] == key and self.verified_patches.get(key, summary) == summary,
            "changed patch evidence after screening",
        )
        self.verified_patches[key] = summary
        return deepcopy(summary)

    def _reviewed(self, cfg, chunk):
        review = self.inputs["review"]
        key = prep.settings(cfg, chunk)
        default = self.case.get("chunked_prefill", True)

        def matches(item):
            raw, mode = _controls({"chunked_prefill": default, **item["config"]})
            return prep.settings(raw, mode) == key and item["runtime_sha256"] == candidate_identity(
                self.image, self.package_sha256, cfg, chunk
            )

        from switch_ascend_review import paired_layout

        paired_layout(cfg)
        require(
            digest(review) == self.billing.grant["review_sha256"]
            and review["case_sha256"] == digest(self.case)
            and self.patch_pin is None
            and any(matches(item) for item in review["candidates"]),
            "unpriced or altered target replica candidate",
        )

    def bind_trial(self, request):
        """Only the currently approved treatment can move from screening to reprofile."""
        if not self.target_replicas:
            return
        meter = self.billing
        cfg = request["treatment"]
        require(
            meter.action in ("screen_and_reprofile", "reprofile_only")
            and meter.request["request_sha256"] == digest(request)
            and request["candidate"] == digest(cfg)
            and digest(request["control"]) == digest(self.case["baseline"]),
            "unapproved target screening trial",
        )
        self._reviewed(cfg, self.case.get("chunked_prefill", True))
        self.trial = deepcopy(request)

    def _guard_trial(self, name, cfg, chunk):
        meter, trial = self.billing, self.trial
        require(
            self.target_replicas
            and name == "new_native"
            and (
                meter.action == "screen_and_reprofile"
                or meter.action == "reprofile_only"
                and meter.active["purpose"] == "reprofile"
            )
            and trial is not None
            and meter.request["request_sha256"] == digest(trial)
            and digest(cfg) == trial["candidate"]
            and chunk is self.case.get("chunked_prefill", True),
            "different replica screening trial or lease",
        )
        self._reviewed(cfg, chunk)

    def _guard_replicas(self, name, config, chunk):
        meter = self.billing
        active, req = meter.active, meter.request
        purpose = active["purpose"]
        source = name == "old_best"
        target = self.target_replicas and name == "new_optimized"
        require(
            config["dp"] > 1
            and active["grant_sha256"] == meter.pin == digest(meter.grant)
            and active["request_sha256"] == digest(req)
            and req["review_sha256"] == meter.grant["review_sha256"],
            "unapproved multi-frontend role, plan or lease",
        )
        if purpose in ("screen", "reprofile"):
            return self._guard_trial(name, config, chunk)
        require(
            self.plan is not None
            and (self.coordinated_dp and name == self.replica_arm or target)
            and digest(self.plan) == self.plan_pin
            and purpose == meter.action
            and (
                purpose == "benchmark"
                and req["plan_sha256"] == self.plan_pin
                and req["section"]
                in [
                    [phase, section]
                    for phase in (
                        ("front", "comparison")
                        if target
                        else ("comparison" if source else "front",)
                    )
                    for section in ("batches", "coverage")
                ]
                or (source or target)
                and purpose == "quality"
            ),
            "unapproved multi-frontend role, plan or lease",
        )
        layout, expected = prep._layout(self.plan["preflight"]["profiles"], name)
        require(
            digest(config) == digest(expected) and chunk is layout.get("chunked_prefill", True),
            "changed reviewed replica settings",
        )
        if target:
            self._reviewed(config, chunk)

    def start(self, name, config, chunk):
        role = prep.ROLES[name]
        side = prep.SIDES[role]
        root = self.roots[side]
        self.billing.guard()
        require(
            self.billing.active and _snapshot(root) == self.snapshots[side],
            "no lease or changed model",
        )
        opts = launch.engine_args(root, config, chunk, self.count)
        coordinated = config["dp"] > 1
        if self.target_replicas and name == "new_optimized":
            require(self.plan and digest(self.plan) == self.plan_pin, "missing target comparison")
            layout, approved = prep._layout(self.plan["preflight"]["profiles"], name)
            require(
                digest(config) == digest(approved) and chunk is layout.get("chunked_prefill", True),
                "changed target replica plan",
            )
        if coordinated or name == self.replica_arm:
            self._guard_replicas(name, config, chunk)
        return _launch(
            self.billing,
            root=root,
            options=opts,
            physical=self.physical,
            visible=self.visible,
            image=self.image,
            timeout=self.timeout,
            stops=self.stops[name],
            coordinated_dp=coordinated,
        )

    def audit(self, record):
        pin = digest(record)
        cycle._record(self.audit_root / (pin + ".json"), record)
        return self.billing.observe(record)

    def recover_failed_reprofile(self, folder, request, prefix, previous_sha256):
        return self.billing.recover_failed_reprofile(
            folder, request, prefix, previous_sha256, audit_root=self.audit_root
        )

    def pending_reprofile_retry(self, request_sha256, previous_sha256):
        return self.billing.pending_reprofile_retry(request_sha256, previous_sha256)

    def events(self, path):
        require(callable(self.event_reader), "no matched source events")
        return self.event_reader(path)

    def open_session(self, name, sid):
        require(self.plan is not None, "no selected plan")
        return self.billing.session(FixedSession(self, name, sid), name, sid)

    def open_profile(self, run_id, settings):
        require(digest(self.profiles) == self.profile_inputs_sha256, "profile prompt drift")
        raw, chunk = _controls(settings)
        _profile_capacity(self.profiles, raw, chunk, bind_layout=self.target_replicas)

        def inspect(engine):
            engine.verify()
            return dict(settings=deepcopy(settings), identity_sha256=self.native)

        session_type = replica_profile.Session if raw["dp"] > 1 else profile.Session
        session = session_type(
            run_id,
            settings,
            launch=lambda: self.start("new_native", raw, chunk),
            inspect=inspect,
            bind_layout=self.target_replicas,
            close=lambda engine: engine.close(),
            prompts=self.profiles,
            worker_pins=self.pins,
            timeout_s=self.timeout,
        )
        return self.billing.profile(session, run_id)

    @contextmanager
    def _activate(self, arm, cfg, sid):
        require(self.screen is None, "overlapping screen")
        require(digest(self.screen_inputs) == self.screen_inputs_sha256, "screen input map drift")
        raw, chunk = _controls(cfg)
        if self.target_replicas and raw["dp"] > 1:
            require(self.trial and arm == self.trial["candidate"], "wrong screening arm")
        engine = self.start("new_native", raw, chunk)
        if isinstance(engine, Replicas):
            with replica_screen.session(
                engine, host=self, arm=arm, settings=cfg, sample_sha256=sid
            ) as proof:
                yield proof
            return
        try:
            ranks = probe.inspect_workers(
                engine, sample_sha256=sid, worker_pins=self.pins, timeout_s=self.timeout
            )
            proofs = _ranks(ranks, cfg, self.count)
            require(all(r["patch_sha256"] is None for r in ranks), "dirty screening workers")
            lease = digest(self.billing.active)
            service = self.audit(
                dict(sample=sid, arm=arm, workers=ranks, engine=engine.verify(), lease_sha256=lease)
            )
            proof = dict(
                activation=deepcopy(cfg),
                sample_id=sid,
                runtime_sha256=self.native,
                rank_proofs={str(i): p for i, p in enumerate(proofs)},
            )
            with screening.Screen(
                engine,
                case=self.case,
                references=self.references,
                prompts=self.prompts,
                input_pins=self.screen_inputs,
                sample_id=sid,
                timeout_s=self.timeout,
            ) as self.screen:
                yield proof
            engine.verify()
            after = probe.inspect_workers(
                engine, sample_sha256=sid, worker_pins=self.pins, timeout_s=self.timeout
            )
            require(
                [r["state_sha256"] for r in ranks] == [r["state_sha256"] for r in after],
                "screen rank state changed",
            )
            stream = self.screen
        finally:
            self.screen = None
            require(engine.close(), "screen engine not released")
        screening.archive_cache(
            self.audit,
            arm,
            proof,
            stream,
            service_sha256=service,
            lease_sha256=lease,
            exit_workers=after,
        )
        proof["released"] = True

    def settle_screen(self, request, receipt):
        require(digest(self.screen_inputs) == self.screen_inputs_sha256, "screen input map drift")
        screening.verify_archives(
            self.case,
            receipt,
            self.audit_root,
            self.screen_inputs,
            self.billing.audit_pins,
            digest(self.billing.active),
        )
        return self.billing.settle_screen(request, receipt)

    def activate(self, arm, cfg, sid):
        return self.billing.screen(self._activate, arm, cfg, sid)

    def stream(self, *args):
        require(self.screen is not None, "no active stream")
        return self.screen.stream(*args)

    @contextmanager
    def _quality(self, name, arm, binding):
        require(
            self.plan
            and arm == self.plan["arms"][name]
            and binding["arm_sha256"] == digest(arm)
            and binding["settings_sha256"] == self.plan["preflight"]["settings_sha256"][name]
            and binding["environment_sha256"] == digest(self.image)
            and binding["clock_sha256"] == self.billing.clock_sha256,
            "quality binding drift",
        )
        case, raw = prep._layout(self.plan["preflight"]["profiles"], name)
        chunk = case.get("chunked_prefill", True)
        sid = digest([binding, uuid.uuid4().hex])
        start = time.perf_counter_ns()
        engine = self.start(name, raw, chunk)
        if isinstance(engine, Replicas):
            with replica_quality.session(
                engine,
                patch=self.patch if name == "new_optimized" else None,
                patch_sha256=self.patch_pin if name == "new_optimized" else None,
                name=name,
                arm=arm,
                binding=binding,
                settings=dict(raw, chunked_prefill=chunk),
                sample_sha256=sid,
                start_ns=start,
                meter=self.billing,
                audit=self.audit,
                worker_pins=self.pins,
                timeout_s=self.timeout,
            ) as value:
                yield value
            return
        try:
            cfg = dict(raw, chunked_prefill=chunk)
            opts = (
                dict(patch=self.patch, patch_sha256=self.patch_pin)
                if name == "new_optimized"
                else {}
            )
            with probe.quality_patch(
                engine,
                name=name,
                sample_sha256=sid,
                worker_pins=self.pins,
                timeout_s=self.timeout,
                **opts,
            ) as rows:
                pins = _ranks(rows, cfg, self.count)
                snap = engine.verify()
                require(
                    binding["template_sha256"] == snap["template_sha256"],
                    "different quality template",
                )
                # Independent one-token service check. Never expose labels to the generator.
                ids = engine.encode("1", add_special_tokens=False)
                params = engine.sampling_factory(n=1, temperature=0.0, seed=0, max_tokens=1)
                internal = engine.add_request(sid, {"prompt_token_ids": ids}, params)
                items = engine.step()
                require(
                    len(items) == 1
                    and items[0].request_id == sid
                    and items[0].finished
                    and list(items[0].prompt_token_ids) == list(ids)
                    and len(items[0].outputs[0].token_ids) == 1
                    and not engine.has_unfinished_requests(),
                    "quality canary incomplete",
                )
                canary = self.audit(
                    dict(
                        sample=sid, internal=internal, ids=ids, output=items[0].outputs[0].token_ids
                    )
                )
                service = self.audit(dict(process=snap, workers=rows, sample=sid))
                active = dict(
                    binding,
                    fresh=True,
                    released=False,
                    start_ns=start,
                    service_sha256=service,
                    lease_sha256=digest(self.billing.active),
                    canary_sha256=canary,
                    rank_proofs=pins,
                )
                yield active, engine, engine.sampling_factory, engine, engine.stop_ids
                engine.verify()
        finally:
            require(engine.close(), "quality engine not released")
        end = time.perf_counter_ns()
        active.update(
            released=True,
            end_ns=end,
            release_sha256=self.audit(
                dict(service=service, exit_ns=end, exitcode=engine.proc.exitcode)
            ),
        )

    def open_quality(self, name, arm, binding):
        return self.billing.quality(self._quality, name, arm, binding)

    def public_vetoes(self):
        path = self.audit_root / "public-vetoes" / self.inputs["review_sha256"]
        if not path.exists():
            return []
        require(not path.is_symlink(), "linked veto history")
        blocked = set()
        for file in path.iterdir():
            require(not file.is_symlink() and file.is_file(), "invalid veto record")
            row = json.loads(file.read_bytes())
            require(
                file.name == digest(row) + ".json"
                and row["review_sha256"] == path.name
                and bound_sha(row["config_sha256"])
                and row["quality"]["veto"] is True,
                "altered public veto",
            )
            blocked.add(row["config_sha256"])
        return sorted(blocked)

    def _quality_admission(self, contract, request):
        check = self.quality_plans[contract["plan_sha256"]]
        require(
            check["request_sha256"]
            == digest({k: v for k, v in request.items() if k not in ("contract_sha256", "paths")})
            and check["timeout_s"] == self.quality_timeout,
            "changed public quality preflight",
        )
        if not check["feasible"]:
            return check, check["status"]
        require(contract["pending"] == check["pending"], "changed public quality availability")
        return check, public_dispatch.remaining(self, check)

    def advance_concurrent(self, result, *, write):
        return concurrent_dispatch.advance(self, result, write=write)

    def concurrent_specs(self, plan, review, grant):
        """Check all three arms before the first built-in service lease."""
        import switch_concurrent_source as sources

        parent = self.billing.grant
        require(
            grant["scope"] == parent["scope"] == review["scope"] == "ascend"
            and grant["resources"] == parent["resources"]
            and grant["hardware_sha256"] == parent["hardware_sha256"]
            and grant["review_sha256"] == digest(review)
            and review["plan_sha256"] == self.plan_pin == digest(self.plan) == digest(plan)
            and review["patch_sha256"] == self.patch_pin
            and (self.patch is None) == (self.patch_pin is None)
            and self.physical == os.getenv("ASCEND_VISIBLE_DEVICES")
            and self.visible == os.getenv("ASCEND_RT_VISIBLE_DEVICES")
            and _mapping(self.physical, self.visible, grant) == self.count,
            "changed service allocation, plan or visibility",
        )
        release = self.image["versions"]["vllm_ascend"]
        require(
            review["source"]["version"] == release
            and sources.inventory("/") == review["source"]
            and launch.audit_image("/", release) == self.image
            and identity(self.image, self.package_sha256) == self.native
            and all(_snapshot(root) == self.snapshots[k] for k, root in self.roots.items()),
            "changed serving frontend, image or checkpoint",
        )
        self.bind_plan(plan, self.patch_pin)
        specs = {}
        for name, role in prep.ROLES.items():
            side = prep.SIDES[role]
            model = str(self.roots[side])
            case, cfg = prep._layout(plan["preflight"]["profiles"], name)
            chunk = case.get("chunked_prefill", True)
            launch._require_sync(launch.engine_args(model, cfg, chunk, self.count))
            card = dict(id=model, root=model, parent=None, max_model_len=cfg["max_model_len"])
            require(
                review["aliases"][name] == digest(card)
                and digest(review["stop_ids"][role]) == digest(self.stops[name])
                and plan["preflight"]["settings_sha256"][name] == prep.settings(cfg, chunk),
                "changed service alias, stop IDs or effective configuration",
            )
            specs[name] = dict(
                name=name,
                arm=self.arms[name],
                config=cfg,
                chunked_prefill=chunk,
                source=review["source"],
                model_path=model,
                model=model,
                stop_ids=self.stops[name],
                patch_sha256=self.patch_pin if name == "new_optimized" else None,
                cleanup_s=review["cleanup_s"],
                timeout_s=review["timeout_s"],
                max_tokens=plan["max_tokens"],
                image=self.image,
                physical=self.physical,
                visible=self.visible,
                resources=grant["resources"],
                snapshot_sha256=self.snapshots[side],
                expires_unix_ns=grant["expires_unix_ns"],
            )
        return deepcopy(specs)

    def public_quality(self, result, initial, base, *, write):
        if not self.quality_request:
            return None
        panel = public_dispatch.dispatch(self, result, initial, base, write=write)
        if panel["veto"] and write:
            folder = self.audit_root / "public-vetoes" / self.inputs["review_sha256"]
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            _, cfg = prep._layout(result["plan"]["preflight"]["profiles"], "new_optimized")
            entry = dict(
                review_sha256=self.inputs["review_sha256"], quality=panel, config_sha256=digest(cfg)
            )
            cycle._record(folder / (digest(entry) + ".json"), entry)
        return panel


def run(
    source,
    target,
    folder,
    *,
    inputs,
    shared,
    grant,
    grant_sha256,
    approve,
    archive,
    archive_sha256,
    release,
    profiles=None,
    references,
    prompts,
    study,
    policy,
    timeout_s=300,
    patch=None,
    delivery_binding=None,
    patch_states=None,
    quality_request=None,
    quality_timeout_s=None,
    sandbox=None,
    event_reader=None,
    coordinated_dp=False,
    target_replicas=False,
    old_original=None,
    concurrent=None,
    **bounds,
):
    """Call from a scheduler-owned, image-local entry point under an __main__ guard."""
    require(
        sys.platform == "linux"
        and grant["scope"] == "ascend"
        and callable(approve)
        and type(timeout_s) is int
        and 1 <= timeout_s <= 600
        and (quality_timeout_s is None or type(quality_timeout_s) is int and quality_timeout_s > 0)
        and bounds.keys()
        <= {
            "max_trials",
            "max_sections",
            "phase",
            "model",
            "operator",
            "expected_sha256",
            "reprofile_review",
            "fixed_sha256",
        }
        and not {"source", "target"}.intersection(inputs),
        "need an authorized Linux session",
    )
    meter = Settlement(shared, grant=grant, grant_sha256=grant_sha256, approve=approve)
    meter.guard()
    image = launch.audit_image("/", release)
    delivery.verify(archive, expected_sha256=archive_sha256, scripts=Path(__file__).parent)
    args = dict(inputs, source=source, target=target)
    if delivery_binding:
        require(
            digest(delivery_binding[0]) == delivery_binding[1]
            and delivery_binding[0]["review_sha256"] == inputs["review_sha256"],
            "different reviewed delivery",
        )
    host = Runtime(
        Path(folder) / "runtime",
        inputs=args,
        meter=meter,
        image=image,
        package_sha256=archive_sha256,
        profiles=profiles,
        references=references,
        prompts=prompts,
        timeout_s=timeout_s,
        patch=patch,
        event_reader=event_reader,
        coordinated_dp=coordinated_dp,
        target_replicas=target_replicas,
        old_original=old_original,
        concurrent=concurrent,
        patch_sha256=delivery_binding[0]["patch_sha256"] if delivery_binding else None,
    )
    host.quality_request = deepcopy(quality_request)
    require(
        (patch is None and patch_states is None)
        or (callable(patch) and type(patch_states) is dict and patch_states),
        "patch states are mandatory for patched runs only",
    )
    host.patch_states = deepcopy(patch_states or {})
    host.quality_timeout = timeout_s if quality_timeout_s is None else quality_timeout_s
    host.sandbox = sandbox
    allocation = host.prepare()
    try:
        result = switch_cycle.run(
            source,
            target,
            folder,
            engine=dict(
                inputs=inputs,
                runtime=host,
                references=references,
                policy=policy,
                study=study,
                timeout_s=timeout_s,
                allocation=allocation,
                delivery=delivery_binding,
                **bounds,
            ),
        )
        result["settlement"] = meter.assert_released()
        if host.verified_patches:
            result["patch_state_evidence"] = deepcopy(host.verified_patches)
        if host.concurrent_head_sha256 is not None:
            result["concurrent_head_sha256"] = host.concurrent_head_sha256
        if host.profile_plan is not None:
            result["profile_plan"] = deepcopy(host.profile_plan)
        if host.quality_plans:
            result["quality_preflight"] = deepcopy(host.quality_plans)
        result["deployment_permitted"] = False
        return result
    except BaseException:
        meter.abort()
        raise

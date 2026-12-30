"""Trusted local orchestration. There are no backend imports, launch commands or device defaults."""

from copy import deepcopy
import hashlib
import json
import uuid

import switch_cycle_recovery as recovery
import switch_cycle_veto as veto
import switch_joint as joint
import switch_large_cycle as fixed
import switch_large_dispatch as dispatch
import switch_large_pair as pair
import switch_large_rank as ranking
import switch_reprofile as profiler
import switch_traffic as traffic
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


def _permit(runtime, action, **fields):
    request = dict(action=action, **fields)
    require(
        runtime.authorize(deepcopy(request)) == digest(request), "missing exact cycle authorization"
    )
    return request


def _callbacks(runtime, run_id, runtime_pin, count):
    from switch_cycle_profile import bind

    return bind(
        runtime.open_profile,
        run_id=run_id,
        identity_sha256=runtime_pin,
        expected_ranks=count,
        journal=runtime.audit,
    )


def _baseline(path, case, runtime, runtime_pin, count, timeout):
    cfg = joint.activation_settings(case, case["baseline"])
    key = digest(cfg)
    run_id = uuid.uuid4().hex
    hooks = _callbacks(runtime, run_id, runtime_pin, count)
    result = None
    with hooks["profile_activation"](deepcopy(cfg)) as proof:
        require(
            proof.get("treatment_sha256") == key and proof.get("identity_sha256") == runtime_pin,
            "wrong baseline engine",
        )
        result = profiler.collect(
            path,
            run_id=run_id,
            identity_sha256=runtime_pin,
            treatment_sha256=key,
            expected_ranks=count,
            step=hooks["profile_step"],
            capture=hooks["profile_capture"],
            timeout_s=timeout,
        )
    require(
        result
        and result["status"] == "collected"
        and proof.get("released") is True
        and proof.get("treatment_sha256") == key
        and proof.get("identity_sha256") == runtime_pin
        and digest(result) == digest(profiler._read(path)),
        "missing or changed baseline release",
    )
    return result


def _history(base, inputs, bundle=None):
    """Reuse the ordinary two-directory evidence ledger for both lookups and decisions."""
    roots = {k: pair.inventory._local(inputs[k]) for k in ("source", "target")}
    case, catalog = inputs["case"], inputs["catalog"]
    inventory, entry = dispatch._admit(roots, case, catalog, inputs.get("integration"))
    pin = hashlib.sha256(bundle.read_bytes()).hexdigest() if bundle else None
    result = pair.run(
        roots["source"],
        roots["target"],
        base / "feedback",
        inventory,
        case,
        catalog,
        entry,
        bundle,
        pin,
        None,
        inspect_only=bundle is None,
    )
    return result if bundle is None else result["record"]["decision"]


def _state(
    folder, inputs, references, policy, study, phase, allocation, expected, *, runtime, case, quotes
):
    require(
        type(study) is str
        and study.isascii()
        and study.replace("-", "").isalnum()
        and len(study) <= 64,
        "invalid study name",
    )
    root = pair.inventory._local(folder)
    for k in ("source", "target"):
        p = pair.inventory._local(inputs[k]).resolve()
        require(
            p != root.resolve() and p not in root.resolve().parents, "keep evidence outside models"
        )
    base = root / "studies" / study
    require(all(not p.is_symlink() for p in (root, base.parent, base)), "linked study")
    if expected is not None:
        require(bound_sha(expected) and base.is_dir(), "missing pinned study")
    base.mkdir(exist_ok=True, parents=True)
    review = inputs["review_sha256"]
    live = veto.current(_history(root, inputs), runtime, case, review, quotes)
    frozen, blocked = veto.freeze(base, live, case, review)
    header = dict(
        schema="switch-engine-cycle/v1",
        cycle_vetoes=frozen,
        initial_screen_header_sha256=case.get(joint.prefix.PIN),
        inputs_sha256=digest(fixed._json(inputs)),
        references_sha256=digest(references),
        policy=policy,
        phase=phase,
        allocation_sha256=digest(allocation),
        study=study,
        scripts={
            k: script_id("switch_" + k + ".py")
            for k in (
                "cycle_engine",
                "cycle_recovery",
                "reprofile_recovery",
                "ascend_baseline",
                "ascend_profile_settlement",
                "ascend_recovery",
                "ascend_resume",
                "ascend_settlement",
                "screen_reprofile",
                "screen_budget",
                "screen_prefix",
                "cycle_veto",
                "large_cycle",
                "large_dispatch",
                "large_rank",
                "large_search",
                "joint",
                "joint_evidence",
                "joint_rank",
                "reprofile",
                "profile_sync",
                "profile_chunks",
                "profile_feedback",
                "profile_export",
                "cycle_profile",
                "rank_runtime",
                "cycle_quality",
                "rewrite_vllm",
                "rewrite_engine",
            )
        },
    )
    journal = fixed._Log(base / "screen", header, expected, True)
    return root, base, header, journal, blocked


def _refuse_if_changed(stored, current):
    require(digest(stored) == digest(current), "screen replay drift")


def _record(path, value):
    raw = json.dumps(fixed._json(value), sort_keys=True, allow_nan=False).encode()
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    require(not path.is_symlink() and path.read_bytes() == raw, "changed private evidence document")


def _binding(delivery, inputs, plan):
    """Tie an independently reviewed patch to just one approved runtime and layout."""
    if delivery is None:
        return None
    binding, pin = delivery
    arms = plan["arms"]
    native = arms["new_native"]["runtime_sha256"]
    candidate = arms["new_optimized"]["runtime_sha256"]
    cfg = plan["preflight"]["profiles"]["configs"]["new_optimized"]
    if binding.get("schema") == "switch-cycle-patch/v2":
        rows = binding.get("candidates")
        require(
            type(rows) is dict
            and candidate in rows
            and digest(binding) == pin
            and candidate != native
            and bound_sha(binding["patch_sha256"])
            and binding
            == dict(
                schema="switch-cycle-patch/v2",
                review_sha256=inputs["review_sha256"],
                native_runtime_sha256=native,
                patch_sha256=binding["patch_sha256"],
                candidates=rows,
            )
            and rows[candidate].keys() == {"config_sha256", "patch_state_sha256"}
            and rows[candidate]["config_sha256"] == digest(cfg)
            and bound_sha(rows[candidate]["patch_state_sha256"]),
            "different reviewed patch candidate or state",
        )
        return binding["patch_sha256"]
    require(
        digest(binding) == pin
        and candidate != native
        and bound_sha(binding["patch_sha256"])
        and binding
        == dict(
            schema="switch-cycle-patch/v1",
            review_sha256=inputs["review_sha256"],
            config_sha256=digest(cfg),
            native_runtime_sha256=native,
            runtime_sha256=candidate,
            patch_sha256=binding["patch_sha256"],
        ),
        "different reviewed patch, runtime or settings",
    )
    return binding["patch_sha256"]


def _gate(runtime, delivery, inputs, plan):
    patch = _binding(delivery, inputs, plan)
    if patch is None:
        return {}
    verify = getattr(runtime, "admit_patch", None)
    require(callable(verify), "missing independent patch-state verifier")
    candidate = plan["arms"]["new_optimized"]["runtime_sha256"]
    summary = verify(deepcopy(plan), patch)
    pin = summary["patch_state_sha256"]
    require(
        bound_sha(pin)
        and summary["runtime_sha256"] == candidate
        and (
            "candidates" not in delivery[0]
            or delivery[0]["candidates"][candidate]["patch_state_sha256"] == pin
        ),
        "different patch-state approval",
    )
    return dict(delivery_sha256=delivery[1], patch_state_sha256=pin)


def _patch_book(runtime, delivery, inputs, entries):
    if delivery is None:
        return {}
    plans = [entry["plan"] for entry in entries]
    ids = [plan["arms"]["new_optimized"]["runtime_sha256"] for plan in plans]
    require(
        ids
        and len(ids) == len(set(ids))
        and (
            set(delivery[0]["candidates"]) == set(ids)
            if "candidates" in delivery[0]
            else len(ids) == 1
        ),
        "need patch evidence for the entire candidate book before screening",
    )
    pins = {
        key: _gate(runtime, delivery, inputs, plan)["patch_state_sha256"]
        for key, plan in zip(ids, plans)
    }
    require(len(set(pins.values())) == len(ids), "shared patch-state proof")
    return dict(patch_states_sha256=digest(pins))


def _finish(root, base, inputs, job, runtime, report, options, delivery=None):
    from switch_rank_runtime import make_factory

    gate = base / "fixed-input.json"
    payload = dispatch.replay(**job)
    patch = _binding(delivery, inputs, payload["plan"])
    if callable(getattr(runtime, "bind_plan", None)):
        runtime.bind_plan(deepcopy(payload["plan"]), patch)
    extra = _gate(runtime, delivery, inputs, payload["plan"])
    report.update(extra)
    if gate.is_file():
        require(not gate.is_symlink(), "linked register")
        initial = joint.load(gate)
    else:
        _permit(
            runtime,
            "open_register",
            review_sha256=inputs["review_sha256"],
            decision_sha256=digest(payload["decision"]),
            plan_sha256=digest(payload["plan"]),
            limit_ns=payload["limit_ns"],
            **extra,
        )
        initial = runtime.register(deepcopy(payload))
        _record(gate, initial)

    def authorize(req):
        if not patch:
            return runtime.authorize(req)
        _permit(runtime, "patched_section", request=req, **extra)
        return digest(req)

    def execute(**kw):
        return fixed.run(
            base / "fixed",
            job=job,
            initial=initial,
            settle=runtime.settle,
            factory=make_factory(runtime.open_session, patch_sha256=patch, journal=runtime.audit),
            audit=runtime.audit,
            authorize=authorize,
            advance_concurrent=getattr(runtime, "advance_concurrent", None),
            **kw,
        )

    request = options.get("quality_request")
    # Validate any supplied pin even on replay. The first call cannot open a quality engine.
    result = execute(**dict(options, quality_activate=None))
    if result["completed_sections"] == 4 and result["performance"]["passed"]:
        pending = fixed._commitment(payload["plan"], result)
        if "concurrent" in result:
            report["concurrent"] = deepcopy(result["concurrent"])
            extra["concurrent_sha256"] = digest(result["concurrent"])
        if pending and result["status"] == "need_concurrent":
            return dict(
                report,
                action="need_concurrent",
                completed_sections=4,
                fixed_sha256=result["progress_sha256"],
                quality="missing",
                performance=result["performance"]["status"],
                reasons=result["budget_reasons"],
                **pending,
            )
        if pending and result["status"] not in ("concurrent_veto", "review_concurrent"):
            require(
                result.get("concurrent", {}).get("status") == "passed"
                and result["performance"]["observation"]["concurrent_sha256"]
                == extra["concurrent_sha256"],
                "need_concurrent",
            )
    contract = result.get("quality_contract")
    if contract:
        report["quality_contract_sha256"] = digest(contract)
    if (
        contract
        and options.get("quality_request")
        and options.get("quality_activate")
        and options["max_sections"]
    ):
        pin = digest(contract)
        require(request.get("contract_sha256", pin) == pin, "changed quality contract")
        _permit(
            runtime,
            "quality",
            contract_sha256=pin,
            progress_sha256=result["progress_sha256"],
            task_sha256=initial["task_sha256"],
            review_sha256=inputs["review_sha256"],
            **extra,
        )
        second = dict(
            options,
            quality_request=dict(options["quality_request"], contract_sha256=pin),
            expected_sha256=result["progress_sha256"],
        )
        result = execute(**second)
        if "concurrent_sha256" in extra:
            require(
                digest(result["concurrent"]) == extra["concurrent_sha256"],
                "changed service result before quality settlement",
            )
    report.update(
        action=result["status"],
        completed_sections=result["completed_sections"],
        fixed_sha256=result["progress_sha256"],
        quality=result["quality"]["status"],
        performance=result["performance"]["status"],
        reasons=result["budget_reasons"],
    )
    if (
        result["completed_sections"] == 4
        and result["status"] == "need_quality"
        and result["performance"]["passed"]
        and request is None
        and callable(getattr(runtime, "public_quality", None))
    ):
        panel = runtime.public_quality(result, initial, base, write=bool(options["max_sections"]))
        if panel:
            report["public_quality"] = panel
            report["business_quality"] = "pending"
            report["action"] = (
                "quality_veto"
                if panel["veto"]
                else "review_public_candidate"
                if panel["public_quality_pass"]
                else "public_quality_pending"
            )
    doc = result["evidence"]
    if doc is not None:
        path = base / ("assessment-" + digest(doc) + ".json")
        _record(path, doc)
        decision = _history(root, inputs, path)
        held = set(report.get("withheld_configs", ())) | set(decision["withheld_configs"])
        feedback = decision["feedback"]
        if report.get("public_quality", {}).get("veto") is True:
            _, cfg = pair.prep._layout(payload["plan"]["preflight"]["profiles"], "new_optimized")
            held.add(digest(cfg))
            # Keep the independent fixed-batch ledger untouched, but never
            # return a positive combined verdict alongside a public regression.
            feedback = dict(feedback, public_quality_veto=True, veto=True, review_candidate=False)
        report.update(feedback=feedback, withheld_configs=sorted(held))
        if decision["action"] == "review_previous_failure":
            report["action"] = "review_previous_failure"
        if report["action"] == "review_engine_candidate":
            require(
                decision["action"] == "review_engine_candidate"
                and decision["feedback"]["review_candidate"],
                "unverified final recommendation",
            )
    return report


def run(
    folder,
    *,
    inputs,
    runtime,
    references,
    policy,
    study,
    phase="decode",
    max_trials=1,
    max_sections=4,
    timeout_s=120,
    model=None,
    operator=None,
    allocation=None,
    expected_sha256=None,
    quality_request=None,
    quality_activate=None,
    fixed_sha256=None,
    delivery=None,
    diagnostic_only=False,
    reprofile_review=None,
):
    """One bounded invocation. The host supplies engines and decisions, never a saved winner."""
    require(
        type(max_trials) is int
        and type(diagnostic_only) is bool
        and 0 <= max_trials <= 64
        and phase in ("prefill", "decode")
        and type(max_sections) is int
        and 0 <= max_sections <= 4
        and type(timeout_s) in (int, float)
        and 0 < timeout_s <= 600,
        "invalid cycle bounds",
    )
    inputs, references, policy, allocation, delivery = deepcopy(
        (inputs, references, policy, allocation, delivery)
    )
    if delivery is not None:
        require(
            len(delivery) == 2
            and digest(delivery[0]) == delivery[1]
            and delivery[0]["review_sha256"] == inputs["review_sha256"]
            and bound_sha(delivery[0]["patch_sha256"]),
            "unbound cycle delivery",
        )
    require(
        inputs.keys()
        <= {
            "source",
            "target",
            "case",
            "catalog",
            "review",
            "review_sha256",
            "integration",
            "screen_integration",
        }
        and policy.keys()
        <= {
            "budget",
            "repeats",
            "output_mode",
            "ttft_ratio",
            "tpot_ratio",
            "throughput_ratio",
            "noise",
            "cost",
            "cache_rate_tolerance",
            "full_lookahead",
            "adaptive_gp",
            "local_speedup_scenario",
            "wall_speedup_goal",
        },
        "untrusted dispatch override",
    )
    review = inputs["review_sha256"]
    if max_trials and inputs["case"].get("traffic") is not None:
        require(
            traffic.fits_window(inputs["case"], timeout_s),
            "arrival window exceeds cycle timeout before baseline",
        )
    screen = {k: v for k, v in inputs.items() if k != "screen_integration"}
    prepared = dispatch.prepare(**screen)
    patch_book = _patch_book(runtime, delivery, inputs, prepared["reserves"]["entries"])
    case = prepared["screen_case"]
    if allocation is not None:
        require(
            digest(allocation[0]) == allocation[1] and not allocation[0]["leases"],
            "need the pinned initial screen allocation",
        )
        case[joint.prefix.PIN] = digest(allocation[0]["header"])
    roots = {k: pair.inventory._local(inputs[k]) for k in ("source", "target")}
    _, entry = dispatch._admit(roots, case, inputs["catalog"], inputs.get("screen_integration"))
    count = joint.screening_space(case, prepared["reserves"])["baseline_estimate"]["devices"]
    runtime_pin = inputs["review"]["new_native"]["runtime_sha256"]
    refs = list(map(digest, references))
    require(
        refs == entry["checkpoints"]["target_references"], "screen references do not match model"
    )
    for i, _ in joint.evidence._groups(case):
        joint.evidence._references(
            case, dict(references=refs), i, references if i is None else references[i]
        )
    quotes = prepared["reserves"]["quotes"]
    root, base, header, log, blocked = _state(
        folder,
        inputs,
        references,
        dict(
            policy,
            diagnostic_only=diagnostic_only,
            profile_inputs_sha256=getattr(runtime, "profile_inputs_sha256", None),
            screen_inputs_sha256=getattr(runtime, "screen_inputs_sha256", None),
            model_sha256=hashlib.sha256(ranking._input(model).read_bytes()).hexdigest()
            if model
            else None,
            operator_sha256=digest(fixed._json(operator)),
            delivery_sha256=delivery[1] if delivery else None,
            **patch_book,
        ),
        study,
        phase,
        allocation,
        expected_sha256,
        runtime=runtime,
        case=case,
        quotes=quotes,
    )
    retry_review = recovery.review_input(
        log, reprofile_review, expected_sha256, allocation, max_trials
    )
    report = dict(
        action="need_baseline",
        steps=[],
        screen_sha256=log.pin,
        withheld_configs=sorted(blocked),
        deployment_permitted=False,
        service_training=False,
        review_sha256=review,
    )
    base_path = base / "baseline"
    baseline_request = dict(
        header_sha256=digest(header),
        review_sha256=review,
        case_sha256=digest(case),
        runtime_sha256=runtime_pin,
        profile_inputs_sha256=getattr(runtime, "profile_inputs_sha256", None),
        screen_inputs_sha256=getattr(runtime, "screen_inputs_sha256", None),
        timeout_s=timeout_s,
    )
    item, repaired = None, False
    if log.next() is None:
        if set(quotes) <= blocked:
            return dict(report, action="review_previous_failure")
        if not max_trials:
            return report
        _permit(runtime, "baseline", **baseline_request)
        log.put("baseline_started", digest(case))
        observed = _baseline(base_path, case, runtime, runtime_pin, count, timeout_s)
        events = runtime.events(base_path) if model else None
    else:
        _refuse_if_changed(log.take("baseline_started"), digest(case))
        if log.next() is None:
            repair = getattr(runtime, "recover_baseline", None)
            # A missing log record never authorizes another launch or a new
            # attribution pass. Repair only a fully archived and paid capture.
            if (
                not max_trials
                or expected_sha256 != log.pin
                or allocation is None
                or model is not None
                or not callable(repair)
                or not (base_path / "receipt.json").is_file()
            ):
                return dict(report, action="interrupted", screen_sha256=log.pin)
            observed = profiler._read(base_path)
            require(
                (base_path / "receipt.json").read_bytes() == profiler._encode(observed)
                and observed["plan"]["treatment_sha256"]
                == digest(joint.activation_settings(case, case["baseline"])),
                "changed baseline original or treatment",
            )
            pin = repair(
                deepcopy(allocation), deepcopy(observed), dict(baseline_request, action="baseline")
            )
            if pin is None:
                return dict(report, action="interrupted", screen_sha256=log.pin)
            require(pin == observed["receipt_sha256"], "different baseline recovery")
            repaired, events = True, None
        else:
            item = log.take("baseline")
            observed = profiler._read(base_path)
            _refuse_if_changed(observed["receipt_sha256"], item["pin"])
            events = item["events"]
    require(observed["plan"]["identity_sha256"] == runtime_pin, "runtime drift")
    profile = observed["profile"]
    report["synthetic_trace"] = profile["synthetic"]
    if allocation is not None and callable(getattr(runtime, "after_baseline", None)):
        # Replay every draw against the same paid baseline, even after more leases
        # have closed. The study header remains bound to the initial grant.
        original = allocation[0]
        source, paid_pin = runtime.after_baseline(deepcopy(allocation), deepcopy(observed))
        limit = source["header"]["limit_ns"]
        require(
            type(limit) is int
            and 0 <= limit < original["header"]["limit_ns"]
            and digest(source) == paid_pin
            and digest(dict(original, header=dict(original["header"], limit_ns=limit))) == paid_pin,
            "different allocation or missing baseline charge",
        )
        report["post_baseline_limit_ns"] = limit
        allocation = source, paid_pin
        case[joint.prefix.PIN] = digest(source["header"])
    snapshot = veto.screen_scope(header, case, review)
    baseline = dict(
        pin=observed["receipt_sha256"],
        events=str(events) if events else None,
        screen_case_sha256=digest(case),
    )
    if item is None:
        log.put("baseline", baseline)
    else:
        _refuse_if_changed(item, baseline)
    if repaired:
        return dict(report, action="baseline_recovered", screen_sha256=log.pin)
    if profile["synthetic"] and not diagnostic_only:
        return dict(report, action="diagnostic_only", screen_sha256=log.pin)
    if "post_baseline_limit_ns" in report:
        if not report["post_baseline_limit_ns"]:
            require(log.next() is None, "screen history after exhausted baseline budget")
            return dict(report, action="budget_review", remaining=0, screen_sha256=log.pin)
        _, entry = dispatch._admit(roots, case, inputs["catalog"], inputs.get("screen_integration"))
    if model:
        model = ranking._input(model)
        profile = joint._attributed_after(profile, ranking._events(events), model)
    opts = dict(joint.defaults(case, profile), runtime_sha256=runtime_pin, references=refs)
    opts.update(policy)
    opts.update(veto.policy_fields(snapshot))
    tuning = dict(profile_dir=base_path, events=events, model=model, policy=opts, receipts=[])
    replay = dict(rewrite_reserves=prepared["reserves"])
    if allocation is not None:
        replay.update(screen_allocation=allocation[0], screen_allocation_sha256=allocation[1])
    fresh = 0
    while True:
        index = len(tuning["receipts"])
        attempt = base / f"trial-{index:04d}"
        rank = ranking.rank(case, entry, **tuning, **replay)
        report.update(
            action=rank["action"],
            screen_sha256=log.pin,
            dominant=rank["dominant"],
            opportunity=rank["opportunity"],
            remaining=rank["remaining"],
            best_screened=rank["best_screened"],
            best_review_candidate=rank["best_review_candidate"],
        )
        if rank["action"] != "screen":
            require(log.next() is None, "unused screen history")
            if diagnostic_only:
                return dict(report, action="diagnostic_only", screen_result=rank["action"])
            if (
                rank["action"] != "screening_pass"
                or rank["best_screened"] != rank["best_review_candidate"]
            ):
                return report
            if rank["best_screened"] in blocked:
                return dict(report, action="review_previous_failure")
            if not max_sections and not (base / "fixed-input.json").exists():
                return dict(report, action="ready_for_fixed_review")
            job = dict(inputs, tuning=tuning)
            if allocation is not None:
                job.update(
                    screen_allocation=replay["screen_allocation"],
                    screen_allocation_sha256=replay["screen_allocation_sha256"],
                )
            if quality_request and quality_activate is None and hasattr(runtime, "open_quality"):
                from switch_cycle_quality import bind

                quality_activate = bind(
                    runtime.open_quality, audit=runtime.audit, timeout_s=int(timeout_s)
                )
            return _finish(
                root,
                base,
                inputs,
                job,
                runtime,
                report,
                dict(
                    max_sections=max_sections,
                    timeout_s=timeout_s,
                    expected_sha256=fixed_sha256,
                    quality_request=quality_request,
                    quality_activate=quality_activate,
                ),
                delivery=delivery,
            )
        request = rank["next_request"]
        pin = digest(request)
        common = dict(
            header_sha256=digest(header),
            review_sha256=review,
            request_sha256=pin,
            profile_sha256=rank["profile_sha256"],
        )

        def rerank(source, stream):
            recovered = dict(
                tuning, receipts=[*tuning["receipts"], stream], after=None, after_events=None
            )
            funded = dict(replay, screen_allocation=source, screen_allocation_sha256=digest(source))
            return ranking.rank(case, entry, **recovered, **funded)

        capture = recovery.Capture(
            attempt, case, request, replay.get("screen_allocation"), phase, rerank
        )
        step = None
        if log.next() is not None:
            started = log.take("started")
            _refuse_if_changed(started["request_sha256"], pin)
            capture.operator = started["operator_review"]
            status = capture.replay(
                log,
                runtime,
                report,
                common,
                retry_review,
                request["candidate"] not in blocked and fresh < max_trials,
                timeout_s,
                reconcile=bool(max_trials and expected_sha256 == log.pin),
            )
            if status is not None:
                return status
            attempt = capture.folder
            if log.next() is not None:
                step = log.take("result")
            elif capture.recovered_step is not None:
                step = capture.recovered_step
            else:
                authorization = capture.approval
                run_id = authorization["run_id"]
                retry_review = None
        else:
            if request["candidate"] in blocked:
                return dict(report, action="review_previous_failure")
            if fresh >= max_trials:
                return dict(report, action="paused", next_request=request)
            run_id = uuid.uuid4().hex
            authorization = _permit(
                runtime,
                "screen_and_reprofile",
                **common,
                run_id=run_id,
                timeout_s=timeout_s,
                previous_sha256=log.pin,
            )
            if callable(getattr(runtime, "bind_trial", None)):
                runtime.bind_trial(deepcopy(request))
            if operator and index == 0 and rank["dominant"] == "compute":
                require(
                    operator.keys() <= {"catalog", "config", "binding"}, "invalid operator request"
                )
                capture.operator = ranking._operator_review(
                    dict(operator, out=base / "operator"),
                    case,
                    profile,
                    opts,
                    model,
                    rank["decision"],
                )
            log.put(
                "started", dict(request_sha256=pin, operator_review=fixed._json(capture.operator))
            )
        if step is None:
            hooks = _callbacks(runtime, run_id, runtime_pin, count)
            settlements = {}
            # Let the original funded trial validate extensions. Use the resulting
            # register to replay the next decision and ultimately the benchmark.
            latest = {}

            def settle(which):
                def close(req, receipt):
                    updated = getattr(runtime, which)(req, receipt)
                    latest["closed"] = deepcopy(updated)
                    return updated

                return close

            if allocation is not None:
                attempts = base / "attempts"
                attempts.mkdir(mode=0o700, exist_ok=True)
                ranking._input(attempts, folder=True)
                if capture.source is None:
                    settlements["settle_screen"] = settle("settle_screen")
                settlements["settle_reprofile"] = settle("settle_reprofile")
            after_paths = []

            def after_events(path):
                name = runtime.events(path)
                after_paths.append(str(name))
                return name

            current, history = replay, tuning["receipts"]
            if capture.source is not None:
                current = dict(
                    replay,
                    screen_allocation=capture.source,
                    screen_allocation_sha256=digest(capture.source),
                )
                history = [*history, capture.receipt]
            try:
                result = joint.trial(
                    case,
                    rank["policy"],
                    profile,
                    base_path,
                    attempt,
                    history=history,
                    references=references,
                    activate=runtime.activate,
                    stream=runtime.stream,
                    run_id=run_id,
                    phase=phase,
                    model_path=model,
                    after_events=after_events if model else None,
                    attempt_dir=base / "attempts",
                    timeout_s=timeout_s,
                    resume_reprofile=capture.source is not None,
                    **hooks,
                    **settlements,
                    **current,
                )
            except Exception:
                if (
                    allocation is None
                    or not callable(getattr(runtime, "failed_reprofile", None))
                    or not (attempt / "reprofile-incident.json").is_file()
                    or not joint.load(attempt / "reprofile-incident.json").get("released")
                ):
                    raise
                return capture.failed(runtime, log, report, authorization, latest.get("closed"))
            paired = result.get("comparison") is not None
            receipt = joint.load(
                attempt
                / (
                    "paired.json"
                    if paired
                    else "screened.json"
                    if (attempt / "screened.json").is_file()
                    else "stream.json"
                )
            )
            require(
                receipt["request_sha256"] == pin and not receipt.get("reprofile_pending"),
                "unsettled trial",
            )
            step = dict(
                operator_review=capture.operator,
                request_sha256=pin,
                receipt_sha256=digest(receipt),
                paired=paired,
                after_events=after_paths[0] if after_paths else None,
                closed=latest.get("closed"),
                stop=result.get("reprofile", {}).get("reason"),
            )
            log.put("result", fixed._json(step))
            fresh += 1
        if step["operator_review"] is not None:
            report["operator_review"] = fixed._json(step["operator_review"])
        require(
            step["request_sha256"] == pin and digest(joint.load(attempt / "request.json")) == pin,
            "changed experiment request",
        )
        receipt = joint.load(
            attempt
            / (
                "paired.json"
                if step["paired"]
                else "screened.json"
                if (attempt / "screened.json").is_file()
                else "stream.json"
            )
        )
        require(digest(receipt) == step["receipt_sha256"], "changed screen receipt")
        capture.verify_result(step, receipt)
        if allocation is not None:
            closed, sha = step["closed"]
            require(digest(closed) == sha, "different closed screening lease")
            replay.update(screen_allocation=closed, screen_allocation_sha256=sha)
        tuning["receipts"].append(receipt)
        tuning.update(
            after=attempt / "after" if step["paired"] else None, after_events=step["after_events"]
        )
        updated = ranking.rank(case, entry, **tuning, **replay)
        row = updated["observations"][-1]
        report["steps"].append(
            dict(
                candidate=request["candidate"],
                gain=row["gain"],
                hard_failures=row["hard_failures"],
                calibration=row["calibration"],
                profile_change=updated["after"],
                receipt_sha256=digest(receipt),
            )
        )
        if capture.recovered_step is not None:
            capture.register_pair(runtime, receipt, updated)
            log.put("result", fixed._json(step))
            return dict(
                report,
                action="reprofile_recovered",
                screen_sha256=log.pin,
                remaining=updated["remaining"],
            )
        if step["stop"] or not step["paired"]:
            return dict(report, action=step["stop"] or "review_screen", screen_sha256=log.pin)

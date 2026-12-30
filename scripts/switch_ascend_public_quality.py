"""Independent public quality panel. Never substitutes for labelled business data."""

from copy import deepcopy
from pathlib import Path

import switch_ascend_templates as templates
import switch_cycle_quality as cycle
from switch_pair_intake import _local
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


DATASETS = ("gsm8k", "longbenchv2", "mmlu", "humaneval")
EXTRA = DATASETS[2:]
SCHEMA = "switch-public-diagnostic/v1"
quality, large = cycle.quality, cycle.large


def _extra():
    import switch_ascend_eval

    return switch_ascend_eval


def _load(ds, path, pin=None):
    if ds in EXTRA:
        grader = _extra()
        pin = pin or grader.dataset_sha256(ds, path)
        return grader.load(ds, path, expected_sha256=pin), pin
    rows, actual = cycle.labels._read(path, ds)
    require(pin is None or pin == actual, "different public dataset")
    return rows, actual


def default_gates(ds, rows):
    """No mean accuracy loss or increased truncation overall or in any declared group."""
    require(ds in DATASETS and rows, "need a labelled public dataset")

    def zero():
        return dict(accuracy_bp=0, truncation_bp=0)

    if ds == "longbenchv2":
        return dict(
            overall=zero(),
            categories={r["length"]: zero() for r in rows},
            difficulty={r["difficulty"]: zero() for r in rows},
        )
    names = {r["category"] for r in rows} if ds in EXTRA else {"all"}
    return dict(overall=zero(), categories={name: zero() for name in sorted(names)})


def _generation(thinking):
    gen = quality.generation(thinking)
    gen["stop"] = {k: gen["stop"].get(k, []) for k in DATASETS}
    gen.update(raw_prompts=["mmlu", "humaneval"], output_limits={"mmlu": 1})
    return gen


def _validate_templates(arms, spec):
    require(
        type(arms) is dict
        and set(arms) == set(large.ARMS)
        and all(map(bound_sha, arms.values()))
        and arms["new_native"] == arms["new_optimized"]
        and digest(arms) == spec["template_sha256"],
        "different arm template binding",
    )
    if spec["datasets"].keys() - set(EXTRA):
        require(digest(None) not in arms.values(), "missing required chat template")


def check_environment(request, roots, image):
    """Reject review/metadata drift before starting even the first screening lease."""
    spec = request["spec"]
    require(spec["environment_sha256"] == digest(image), "different public evaluation environment")
    current = templates.inspect_pair(**roots)
    if "arm_templates" in request:
        _validate_templates(request["arm_templates"], spec)
        require(request["arm_templates"] == current["arm_templates"], "changed model templates")
    else:
        require(
            current["shared_template"]
            and spec["template_sha256"] == current["source"]["template_sha256"]
            and (
                current["source"]["template_available"] or not spec["datasets"].keys() - set(EXTRA)
            ),
            "shared template unavailable, prepare from both model roots",
        )
    return current


def prepare(
    paths, *, environment_sha256, template_sha256=None, model_roots=None, thinking=False, gates=None
):
    """Build the public request from the local originals. No model or sandbox launch."""
    gates = {} if gates is None else deepcopy(gates)
    if model_roots is not None:
        require(
            template_sha256 is None
            and type(model_roots) is dict
            and model_roots.keys() == {"source", "target"},
            "need exactly one template source",
        )
        pair = templates.inspect_pair(**model_roots)
        template_sha256 = pair["template_sha256"]
    require(
        type(paths) is dict
        and paths.keys() <= set(DATASETS)
        and type(gates) is dict
        and gates.keys() <= paths.keys()
        and bound_sha(environment_sha256)
        and bound_sha(template_sha256),
        "invalid public request",
    )
    files, datasets = {}, {}
    for ds in DATASETS:
        path = paths.get(ds)
        if not path or not _local(path).exists():
            continue
        rows, pin = _load(ds, path)
        datasets[ds] = dict(
            dataset_sha256=pin, count=len(rows), gates=gates.get(ds, default_gates(ds, rows))
        )
        files[ds] = str(Path(path).absolute())
    spec = dict(
        environment_sha256=environment_sha256,
        template_sha256=template_sha256,
        generation=_generation(thinking),
        datasets=datasets,
    )
    request = dict(spec=spec, paths=files)
    if model_roots is not None:
        _validate_templates(pair["arm_templates"], spec)
        request["arm_templates"] = pair["arm_templates"]
    return request


def _bind(plan, observation, request, sandbox):
    large._check(plan, observation)
    quality.workload.check(plan)
    require(
        observation["plan_sha256"] == digest(plan)
        and observation["dataset_sha256"] == quality.workload.SHA256
        and observation["scope"] == plan["scope"]
        and "preflight" in plan
        and (plan["scope"] == "fixture" or plan["preflight"]["engine_inputs_checked"] is True),
        "need the same reviewed plan and performance observation",
    )
    require(
        type(request) is dict
        and request.keys() <= {"spec", "paths", "contract_sha256", "arm_templates"},
        "unknown public request field",
    )
    spec = deepcopy(request["spec"])
    quality._fields(spec, "environment_sha256 template_sha256 generation datasets")
    source, paths = spec["datasets"], request["paths"]
    require(
        type(source) is dict
        and type(paths) is dict
        and paths.keys() == source.keys() <= set(DATASETS)
        and bound_sha(spec["environment_sha256"])
        and bound_sha(spec["template_sha256"]),
        "invalid public datasets or environment",
    )
    gen = spec["generation"]
    require(
        any(
            digest(gen) in (digest(quality.generation(t)), digest(_generation(t)))
            for t in (False, True)
        ),
        "sampling or stop policy drift",
    )
    spec["generation"] = _generation(gen["enable_thinking"])
    scorer = quality._scorer()
    prompts, refs, samples, records, files, missing = {}, {}, {}, {}, {}, {}
    pins = set()
    for ds in DATASETS:
        if ds not in source:
            missing[ds] = "missing_dataset"
            continue
        item = source[ds]
        quality._fields(item, "dataset_sha256 count gates")
        pin = item["dataset_sha256"]
        require(
            bound_sha(pin)
            and pin != quality.workload.SHA256
            and pin not in pins
            and type(item["count"]) is int
            and item["count"] > 0,
            "invalid public source",
        )
        pins.add(pin)
        rows, _ = _load(ds, paths[ds], pin)
        require(len(rows) == item["count"], "public dataset coverage")
        if ds == "humaneval" and sandbox is None:
            missing[ds] = "missing_sandbox"
            continue
        files[ds] = str(Path(paths[ds]).absolute())
        if ds in EXTRA:
            records[ds] = rows
            pairs = [_extra().build_case(ds, row) for row in rows]
            prompts[ds] = tuple(p for p, r in pairs)
            refs[ds] = [r for p, r in pairs]
            samples[ds] = [
                dict(
                    id=digest([ds, row["id"]]),
                    category=row["category"],
                    prompt_sha256=quality.text_pin(p),
                    reference_sha256=quality.text_pin(r),
                )
                for row, (p, r) in zip(rows, pairs)
            ]
            for _, ids, limits in quality._groups(ds, samples[ds], item["gates"]):
                quality.pairs.validate(ids, limits)
        else:
            samples[ds], refs[ds] = quality._data(ds, files[ds], item, scorer)
            prompts[ds] = tuple(scorer["build_case"](ds, row)[0] for row in rows)
            require(
                [quality.text_pin(p) for p in prompts[ds]]
                == [s["prompt_sha256"] for s in samples[ds]],
                "public prompt drift",
            )
    sandbox_pin = None
    if "humaneval" in samples:
        require(
            isinstance(sandbox, (_extra().RunscSandbox, _extra().TrustedJudge)),
            "independent execution sandbox required",
        )
        sandbox_pin = digest(sandbox.identity)

    def score_batch(ds, predictions):
        if ds == "humaneval":
            require(digest(sandbox.identity) == sandbox_pin, "different sandbox")
        grading = _extra().score(
            ds, records[ds], predictions, sandbox=sandbox if ds == "humaneval" else None
        )
        return grading

    scorer["score_batch"] = score_batch
    scripts = dict(
        quality._scripts(),
        public_quality=script_id("switch_ascend_public_quality.py"),
        collector=script_id("switch_cycle_quality.py"),
        large_quality=script_id("switch_large_quality.py"),
    )
    if source.keys() & set(EXTRA):
        scripts["public_grader"] = script_id("switch_ascend_eval.py")
    contract = dict(
        schema=SCHEMA,
        scope=plan["scope"],
        plan_sha256=digest(plan),
        observation_sha256=digest(observation),
        spec=spec,
        scripts=scripts,
        arms={
            name: dict(
                arm_sha256=digest(plan["arms"][name]),
                settings_sha256=plan["preflight"]["settings_sha256"][name],
                devices=plan["arms"][name]["devices"],
            )
            for name in large.ARMS
        },
        datasets=list(samples),
        samples=samples,
        pending=missing,
        business_pending=True,
        sandbox_sha256=sandbox_pin,
    )
    if "arm_templates" in request:
        _validate_templates(request["arm_templates"], spec)
        if observation["same_tokenizer"]:
            require(
                len(set(request["arm_templates"].values())) == 1,
                "same tokenizer, different templates",
            )
        contract["arm_templates"] = deepcopy(request["arm_templates"])
        scripts["templates"] = script_id("switch_ascend_templates.py")
    return contract, refs, scorer, prompts, files


def freeze(plan, observation, request, *, sandbox=None):
    """Obtain independent review of the returned contract and retain its digest externally."""
    return _bind(plan, observation, request, sandbox)[0]


def _grade(prepared, execution, missing):
    """Run isolated grading off the inference lease. Do not retry incomplete code judgments."""
    contract, _, scorer, _, _ = prepared
    claims = set()
    for ds in EXTRA:
        if ds not in contract["datasets"]:
            continue
        try:
            for name in large.ARMS:
                for run in execution["arms"][name]["datasets"][ds]:
                    rows = run["rows"]
                    require(digest(rows) == run["raw_sha256"], "changed public answers")
                    grades = scorer["score_batch"](ds, [r["response_text"] for r in rows])
                    outcomes = grades["outcomes"]
                    require(
                        type(outcomes) is list
                        and len(outcomes) == len(rows)
                        and all(type(v) is bool for v in outcomes),
                        "incomplete public grading",
                    )
                    if ds == "humaneval":
                        judgments = grades["judgments"]
                        require(len(judgments) == len(rows), "missing code judgments")
                        for receipt, success in zip(judgments, outcomes):
                            require(
                                receipt["isolation_sha256"] == contract["sandbox_sha256"]
                                and receipt["status"] in ("passed", "failed", "timed_out")
                                and success == (receipt["status"] == "passed"),
                                "wrong code judgment",
                            )
                            for key in ("evidence_sha256", "request_sha256"):
                                require(
                                    bound_sha(receipt[key]) and receipt[key] not in claims,
                                    "reused isolated code judgment",
                                )
                                claims.add(receipt[key])
                        run["judgments"] = deepcopy(judgments)
                    for row, correct in zip(rows, outcomes):
                        row["correct"] = correct
                    run["raw_sha256"] = digest(rows)
        except _extra().SandboxUnavailable:
            if ds != "humaneval":
                raise
            missing[ds] = "sandbox_unavailable"
    return [ds for ds in contract["datasets"] if ds not in missing]


def _panel(contract, execution, baseline, candidate, comparable):
    reports = {}
    for ds in contract["datasets"]:
        paired = []
        for name in (baseline, candidate):
            runs = execution["arms"][name]["datasets"][ds]
            require(len(runs) == 3, "missing public round")
            scored = []
            for n, run in enumerate(runs, 1):
                require(
                    run["round"] == n and run["raw_sha256"] == digest(run["rows"]),
                    "changed public round",
                )
                rows = [
                    dict(
                        id=row["id"],
                        correct=row["correct"],
                        truncated=row["finish_reason"] == "length"
                        and not (
                            ds == "mmlu" and row["response_text"].strip() in ("A", "B", "C", "D")
                        ),
                    )
                    for row in run["rows"]
                ]
                scored.append(dict(run, rows=rows))
            paired.append(scored)
        report = quality._compare(
            ds, contract["samples"][ds], contract["spec"]["datasets"][ds]["gates"], paired
        )
        if "arm_templates" in contract:
            traces = [
                run["rendering"]
                for name in (baseline, candidate)
                for run in execution["arms"][name]["datasets"][ds]
            ]
            expected = digest([r["prompt_sha256"] for r in contract["samples"][ds]])
            exact = (
                len({r["rendered_sha256"] for r in traces}) == 1
                and all(
                    r["roundtrip_exact"] is True and r["prompt_preserved"] is True for r in traces
                )
                and (ds not in EXTRA or traces[0]["rendered_sha256"] == expected)
            )
            # A request-level diagnostic never relaxes the formal same-tokenizer gate.
            report["text_input_verified"] = exact
            report["text_diagnostic"] = report["verdict"] if exact else "inconclusive"
            if not exact:
                report["verdict"] = "inconclusive"
        reports[ds] = report
    return dict(
        same_tokenizer=comparable,
        datasets=reports,
        verdict=large._worst([item["verdict"] for item in reports.values()])
        if comparable
        else "inconclusive",
    )


def collect(plan, observation, request, *, activate=None, authorize=None, sandbox=None):
    """Capture each available dataset over three arms and three rounds. Keep the two gates separate."""
    request = deepcopy(request)
    prepared = _bind(plan, observation, request, sandbox)
    contract = prepared[0]
    pin = digest(contract)
    result = dict(
        status="business_pending",
        business_pending=True,
        passed=False,
        veto=False,
        scope=plan["scope"],
        public_status="pending",
        public_quality_pass=False,
        pending=deepcopy(contract["pending"]),
        datasets={},
        comparisons={},
        quality_evidence=False,
        service_evidence=False,
        deployment_permitted=False,
        contract_sha256=pin,
    )

    def pending(reason):
        return dict(quality=dict(result, reason=reason), evidence=None)

    if not contract["datasets"]:
        return pending("missing_public_inputs")
    if request.get("contract_sha256") is None:
        return pending("missing_contract_pin")
    require(request["contract_sha256"] == pin, "changed public contract")
    if not callable(activate):
        return pending("missing_quality_engine")
    if not callable(authorize):
        return pending("missing_authorization")
    op = dict(
        action="quality",
        purpose="public_diagnostic",
        contract_sha256=pin,
        plan_sha256=digest(plan),
        observation_sha256=digest(observation),
        datasets=list(contract["datasets"]),
        sandbox_sha256=contract["sandbox_sha256"],
    )
    require(authorize(deepcopy(op)) == digest(op), "public quality authorization denied")
    require(
        digest(plan) == op["plan_sha256"] and digest(observation) == op["observation_sha256"],
        "changed approved public inputs",
    )
    evidence = cycle._capture(
        plan, observation, prepared, activate, datasets_to_collect=tuple(contract["datasets"])
    )
    execution = evidence["execution"]
    require(
        digest(freeze(plan, observation, request, sandbox=sandbox)) == pin,
        "changed public inputs during measurement",
    )
    scored = _grade(prepared, execution, result["pending"])
    if not scored:
        return dict(quality=dict(result, reason="no_public_scores"), evidence=evidence)
    contract = dict(contract, datasets=scored)
    old, native, new = "old_best", "new_native", "new_optimized"
    panels = {
        arm: _panel(contract, execution, arm, new, arm == native or observation["same_tokenizer"])
        for arm in (native, old)
    }
    by_dataset = {}
    for ds in contract["datasets"]:
        verdict = large._worst(
            [
                p["datasets"][ds]["verdict"] if p["same_tokenizer"] else "inconclusive"
                for p in panels.values()
            ]
        )
        by_dataset[ds] = dict(
            verdict=verdict,
            count=len(contract["samples"][ds]),
            metric={"mmlu": "accuracy_exact_letter", "humaneval": "pass@1"}.get(ds, "accuracy"),
            arms={
                name: [
                    sum(r["correct"] for r in run["rows"]) / len(run["rows"])
                    for run in execution["arms"][name]["datasets"][ds]
                ]
                for name in large.ARMS
            },
        )
    overall = large._worst([p["verdict"] for p in panels.values()])
    engine = plan["scope"] == "offline_engine"
    if "arm_templates" in contract:
        result["text_diagnostic"] = {
            ds: large._worst([p["datasets"][ds]["text_diagnostic"] for p in panels.values()])
            for ds in scored
        }
        # A matched text regression blocks the candidate even when its tokenizer changed.
        if "regression" in result["text_diagnostic"].values():
            overall = "regression"
    result.update(
        public_status="regression"
        if overall == "regression"
        else "pending"
        if result["pending"]
        else overall,
        public_quality_pass=engine
        and not result["pending"]
        and set(scored) == set(DATASETS)
        and overall == "within_limits",
        veto=engine and overall == "regression",
        comparisons=panels,
        datasets=by_dataset,
        native_vs_old=_panel(contract, execution, old, native, observation["same_tokenizer"]),
        execution_sha256=digest(execution),
    )
    return dict(quality=result, evidence=evidence)

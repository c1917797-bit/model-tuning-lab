"""Freeze a paired quality protocol, rescore private detail, and verify exact-plan vetoes.

Only offline replay. The authoritative scorer is the repository's pinned HYPIC
implementation. Never dispatch requests or use code paths supplied by a report.
"""

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import runpy

import switch_quality_pairs as pairs
import switch_query_rewrite as workload
from switch_rewrite_separation import fingerprint
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

SCORER = (
    workload.ROOT
    / ".agents/workstreams/WS-20260904-qwen38-dense-paper-to-ascend"
    / "hypic_quality_eval.py"
)
HYPIC = "9c8cf4204964220acd31adc8a3f73332374f123e1b8681a522b33eff33504cc0"
DATASETS = ("gsm8k", "longbenchv2", "business")
ARMS = ("new_native", "new_optimized")
CONTRACT = "switch-quality-plan/v1"
PROOF = "switch-quality-replay/v1"
_HEAD = "contract_sha256 evaluated_on arms"
_SERVICE = (
    "arm_sha256 settings_sha256 environment_sha256 template_sha256 generation "
    "clock_sha256 start_ns end_ns lease_sha256 service_sha256 release_sha256 "
    "rank_proofs canary_sha256 datasets"
)


def _fields(obj, keys):
    require(type(obj) is dict and obj.keys() == set(keys.split()), "quality evidence fields")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def text_pin(text):
    return _sha(text.encode("utf-8"))


def _scorer():
    require(_sha(SCORER.read_bytes()) == HYPIC, "HYPIC evaluator drift")
    return runpy.run_path(str(SCORER))


def _scripts():
    return dict(
        hypic=HYPIC,
        evaluator=script_id("switch_rewrite_quality.py"),
        pairs=script_id("switch_quality_pairs.py"),
    )


def generation(thinking=False):
    require(type(thinking) is bool, "boolean thinking flag required")
    return dict(
        enable_thinking=thinking,
        max_output_tokens=2048 if thinking else 1024,
        temperature=0,
        seed=0,
        ignore_eos=False,
        stop={"gsm8k": ["Question"], "longbenchv2": [], "business": []},
        stream=False,
        concurrency=32,
        repetitions=3,
    )


def _spec(spec):
    _fields(spec, "environment_sha256 template_sha256 generation datasets")
    require(
        bound_sha(spec["environment_sha256"])
        and bound_sha(spec["template_sha256"])
        and digest(spec["generation"]) in (digest(generation()), digest(generation(True))),
        "invalid quality environment or generation protocol",
    )
    _fields(spec["datasets"], " ".join(DATASETS))
    for src in spec["datasets"].values():
        _fields(src, "dataset_sha256 count gates")
        require(
            bound_sha(src["dataset_sha256"])
            and src["dataset_sha256"] != workload.SHA256
            and type(src["count"]) is int
            and src["count"] > 0,
            "need a labelled, predeclared quality dataset",
        )
    require(
        len({s["dataset_sha256"] for s in spec["datasets"].values()}) == len(DATASETS),
        "quality datasets must be distinct",
    )


def _data(name, path, source, scorer):
    raw = Path(path).read_bytes()
    require(_sha(raw) == source["dataset_sha256"], "quality dataset changed")
    if name == "longbenchv2":
        rows = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=workload._unique)
    else:
        rows = [
            json.loads(row, object_pairs_hook=workload._unique)
            for row in raw.decode("utf-8-sig").splitlines()
        ]
    require(type(rows) is list and len(rows) == source["count"], "quality dataset coverage")
    samples, refs = [], []
    for index, row in enumerate(rows):
        require(
            type(row) is dict
            and type(row.get("question")) is str
            and row["question"].strip()
            and type(row.get("answer")) is str
            and row["answer"].strip(),
            "quality sample lacks a prompt or label",
        )
        if name == "business":
            _fields(row, "id question answer category")
            identity, category = row["id"], row["category"]
            prompt, reference = row["question"], row["answer"].strip()
        else:
            if name == "gsm8k":
                require(row["answer"].count("#### ") == 1, "invalid GSM8K reference")
            else:
                require(row["answer"].strip() in ("A", "B", "C", "D"), "invalid LongBench choice")
            prompt, reference = scorer["build_case"](name, row)
            identity = row.get("_id", str(index))
            category = row.get("length") if name == "longbenchv2" else "all"
        require(
            type(identity) in (str, int) and str(identity).strip() and reference.strip(),
            "missing quality identity or answer",
        )
        samples.append(
            dict(
                id=digest([name, identity]),
                category=category,
                prompt_sha256=text_pin(prompt),
                reference_sha256=text_pin(reference),
            )
        )
        if name == "longbenchv2":
            samples[-1]["difficulty"] = row.get("difficulty")
        refs.append(reference)
    for _, ids, gates in _groups(name, samples, source["gates"]):
        pairs.validate(ids, gates)
    return samples, refs


def _groups(name, samples, gates):
    axes = {"categories": "category"}
    if name == "longbenchv2":
        axes["difficulty"] = "difficulty"
    _fields(gates, "overall " + " ".join(axes))
    for axis, field in axes.items():
        ids = [dict(id=s["id"], category=s[field]) for s in samples]
        yield axis, ids, dict(overall=gates["overall"], categories=gates[axis])


def _compare(name, samples, gates, runs):
    details = {}
    for arm in runs:
        for run in arm:
            pin = digest(run["rows"])
            require(
                details.setdefault(run["raw_sha256"], pin) == pin,
                "conflicting scores for the same raw quality detail",
            )
    paired = [[run["rows"] for run in arm] for arm in runs]
    groups = _groups(name, samples, gates)
    _, ids, limits = next(groups)
    report = pairs.compare(ids, *paired, limits)
    for axis, ids, limits in groups:
        other = pairs.compare(ids, *paired, limits)
        report[axis] = other["categories"]
        report["reasons"].extend(
            axis + reason[len("categories") :]
            for reason in other["reasons"]
            if reason.startswith("categories.")
        )
        if report["verdict"] == "within_limits" or other["verdict"] == "regression":
            report["verdict"] = other["verdict"]
    return report


def _arms(plan):
    return {
        name: dict(
            arm_sha256=digest(plan["arms"][name]),
            settings_sha256=plan["preflight"]["settings_sha256"][name],
            devices=plan["arms"][name]["devices"],
        )
        for name in ARMS
    }


def _prepare(plan, observation, spec, paths):
    from switch_rewrite_history import _version

    workload.check(plan)
    require(
        observation["review_code_sha256"] == _version()
        and observation["plan_sha256"] == digest(plan)
        and observation["dataset_sha256"] == workload.SHA256
        and observation["scope"] == plan["scope"]
        and plan["scope"] in ("fixture", "offline_engine")
        and "preflight" in plan
        and (plan["scope"] == "fixture" or plan["preflight"]["engine_inputs_checked"]),
        "quality needs the same checked switch plan",
    )
    _spec(spec)
    _fields(paths, " ".join(DATASETS))
    scorer = _scorer()
    samples, refs = {}, {}
    for name in DATASETS:
        samples[name], refs[name] = _data(name, paths[name], spec["datasets"][name], scorer)
    return (
        dict(
            schema=CONTRACT,
            scope=plan["scope"],
            plan_sha256=digest(plan),
            observation_sha256=digest(observation),
            spec=spec,
            scripts=_scripts(),
            arms=_arms(plan),
            samples=samples,
        ),
        refs,
        scorer,
    )


def freeze(plan, observation, spec, paths):
    return _prepare(plan, observation, spec, paths)[0]


def _score(name, samples, refs, rows, scorer, cap):
    require(type(rows) is list and len(rows) == len(samples), "incomplete quality round")
    scores = []
    for row, sample, ref in zip(rows, samples, refs):
        _fields(
            row,
            "id prompt_sha256 reference_sha256 ok response_text response_sha256 "
            "prediction_sha256 correct input_tokens output_tokens finish_reason",
        )
        require(
            all(row[k] == sample[k] for k in ("id", "prompt_sha256", "reference_sha256"))
            and row["ok"] is True
            and type(row["input_tokens"]) is int
            and row["input_tokens"] > 0
            and type(row["output_tokens"]) is int
            and 0 < row["output_tokens"] <= cap
            and row["finish_reason"] in ("length", "stop")
            and (row["finish_reason"] != "length" or row["output_tokens"] == cap),
            "quality row order, input, failure or termination mismatch",
        )
        text = row["response_text"]
        require(
            type(text) is str and text_pin(text) == row["response_sha256"], "quality response drift"
        )
        if name == "business":
            prediction = text.strip()
            correct = prediction == ref
        else:
            prediction, correct = scorer["score_case"](name, text, ref)
        require(
            row["prediction_sha256"] == text_pin(prediction) and row["correct"] is correct,
            "quality rescore mismatch",
        )
        scores.append(
            dict(id=row["id"], correct=correct, truncated=row["finish_reason"] == "length")
        )
    return scores


def _runs(arm, name, contract, observation, after, claimed, *, scoring=None):
    _fields(arm, _SERVICE)
    spec = contract["spec"]
    info = contract["arms"][name]
    require(
        all(arm[k] == info[k] for k in ("arm_sha256", "settings_sha256"))
        and all(
            digest(arm[k]) == digest(spec[k])
            for k in ("environment_sha256", "template_sha256", "generation")
        )
        and arm["clock_sha256"] == observation["clock_sha256"]
        and type(arm["start_ns"]) is int
        and type(arm["end_ns"]) is int
        and after < arm["start_ns"] < arm["end_ns"]
        and type(arm["rank_proofs"]) is list
        and len(arm["rank_proofs"]) == info["devices"],
        "quality arm, generation, rank count or service lifetime mismatch",
    )

    def claim(value):
        require(bound_sha(value) and fingerprint(value) not in claimed, "reused quality execution")
        claimed.add(fingerprint(value))

    for identity in ("lease_sha256", "service_sha256", "release_sha256", "canary_sha256"):
        claim(arm[identity])
    for proof in arm["rank_proofs"]:
        claim(proof)
    _fields(arm["datasets"], " ".join(DATASETS))
    data = {}
    for dataset in DATASETS:
        runs = arm["datasets"][dataset]
        require(type(runs) is list and len(runs) == 3, "need three complete quality rounds")
        data[dataset] = []
        for n, run in enumerate(runs, 1):
            _fields(run, "round run_sha256 raw_sha256 rows")
            require(
                type(run["round"]) is int and run["round"] == n and bound_sha(run["raw_sha256"]),
                "wrong quality round or raw detail",
            )
            claim(run["run_sha256"])
            if scoring is not None:
                refs, scorer, lengths = scoring
                require(digest(run["rows"]) == run["raw_sha256"], "quality detail drift")
                rows = _score(
                    dataset,
                    contract["samples"][dataset],
                    refs[dataset],
                    run["rows"],
                    scorer,
                    spec["generation"]["max_output_tokens"],
                )
                for row in run["rows"]:
                    key = (dataset, row["id"])
                    require(
                        lengths.setdefault(key, row["input_tokens"]) == row["input_tokens"],
                        "effective quality input length differs across arms or rounds",
                    )
                run = dict(run, rows=rows)
            data[dataset].append(run)
    return dict(arm, datasets=data)


def _validate_contract(contract, observation, plan):
    _fields(contract, "schema scope plan_sha256 observation_sha256 spec scripts arms samples")
    require(
        contract["schema"] == CONTRACT
        and contract["scope"] == observation["scope"]
        and contract["plan_sha256"] == observation["plan_sha256"]
        and contract["observation_sha256"] == digest(observation)
        and contract["scripts"] == _scripts(),
        "quality contract or scorer changed",
    )
    if plan is not None:
        require(
            digest(plan) == contract["plan_sha256"]
            and digest(contract["arms"]) == digest(_arms(plan)),
            "quality arms differ from checked candidate",
        )
    _spec(contract["spec"])
    _fields(contract["arms"], " ".join(ARMS))
    for arm in contract["arms"].values():
        _fields(arm, "arm_sha256 settings_sha256 devices")
        require(
            bound_sha(arm["arm_sha256"])
            and bound_sha(arm["settings_sha256"])
            and type(arm["devices"]) is int
            and arm["devices"] > 0,
            "invalid frozen quality arm",
        )
    _fields(contract["samples"], " ".join(DATASETS))
    for name, samples in contract["samples"].items():
        require(
            type(samples) is list and len(samples) == contract["spec"]["datasets"][name]["count"],
            "incomplete frozen quality dataset",
        )
        for sample in samples:
            fields = "id category prompt_sha256 reference_sha256"
            _fields(sample, fields + " difficulty" if name == "longbenchv2" else fields)
            require(
                bound_sha(sample["prompt_sha256"]) and bound_sha(sample["reference_sha256"]),
                "unbound quality input",
            )


def _adjudicate(contract, observation, execution, *, scoring=None):
    _fields(execution, _HEAD)
    _fields(execution["arms"], " ".join(ARMS))
    day = execution["evaluated_on"]
    require(
        type(day) is str
        and date.fromisoformat(day).isoformat() == day
        and day <= date.today().isoformat()
        and execution["contract_sha256"] == digest(contract),
        "quality date or contract differs",
    )
    claimed = set(observation["proofs"])
    if scoring is not None:
        scoring = (*scoring, {})
    arms = {}
    after = observation["released_ns"]
    for name in ARMS:
        arms[name] = _runs(
            execution["arms"][name], name, contract, observation, after, claimed, scoring=scoring
        )
        after = arms[name]["end_ns"]
    reports = {}
    for dataset in DATASETS:
        reports[dataset] = _compare(
            dataset,
            contract["samples"][dataset],
            contract["spec"]["datasets"][dataset]["gates"],
            [arms[name]["datasets"][dataset] for name in ARMS],
        )
    outcomes = [r["verdict"] for r in reports.values()]
    verdict = next(v for v in ("regression", "inconclusive", "within_limits") if v in outcomes)
    return (
        dict(execution, arms=arms),
        dict(
            scope=contract["scope"],
            verdict=verdict,
            datasets=reports,
            service_evidence=False,
            quality_evidence=False,
            deployment_permitted=False,
        ),
        sorted(claimed.difference(observation["proofs"])),
    )


def replay(plan, observation, contract, pin, paths, execution):
    require(bound_sha(pin) and pin == digest(contract), "need independently pinned quality plan")
    rebuilt, refs, scorer = _prepare(plan, observation, contract["spec"], paths)
    require(digest(rebuilt) == pin, "changed quality inputs or scorer")
    compact, stats, ids = _adjudicate(rebuilt, observation, execution, scoring=(refs, scorer))
    return dict(schema=PROOF, contract=rebuilt, execution=compact, proofs=ids, summary=stats)


def rejection(proof, observation, review, plan):
    """Recompute all three summaries on import. The independent review pins raw replay."""
    _fields(proof, "schema contract execution proofs summary")
    require(
        proof["schema"] == PROOF and digest(proof) == review["quality_rejection_sha256"],
        "different quality proof",
    )
    _validate_contract(proof["contract"], observation, plan)
    day = proof["execution"]["evaluated_on"]
    if "reviewed_on" in review:
        require(
            review["observed_on"] <= day <= review["reviewed_on"],
            "quality evaluation outside observation and review dates",
        )
    _, stats, ids = _adjudicate(proof["contract"], observation, proof["execution"])
    require(
        digest(stats) == digest(proof["summary"])
        and ids == proof["proofs"]
        and stats["verdict"] == "regression",
        "no verified paired quality regression",
    )
    return {k: v["reasons"] for k, v in stats["datasets"].items() if v["verdict"] == "regression"}


def main(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("quality-freeze", "quality-replay"))
    cli.add_argument("checked", type=Path)
    cli.add_argument("observation", type=Path)
    cli.add_argument("source", type=Path, help="spec for freeze, pinned contract for replay")
    cli.add_argument("--dataset", action="append", nargs=2, required=True, metavar=("NAME", "PATH"))
    cli.add_argument("--contract-sha256")
    cli.add_argument("--evidence", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    read = workload._load
    plan, record, source = map(read, (args.checked, args.observation, args.source))
    paths = dict(args.dataset)
    require(len(paths) == len(args.dataset), "duplicate dataset argument")
    if args.action == "quality-freeze":
        require(args.evidence is None and args.contract_sha256 is None, "freeze before execution")
        data = freeze(plan, record, source, paths)
        brief = dict(contract_sha256=digest(data), scope=plan["scope"], device_requested=False)
    else:
        require(args.evidence is not None, "missing private quality details")
        data = replay(plan, record, source, args.contract_sha256, paths, read(args.evidence))
        brief = dict(data["summary"], replay_sha256=digest(data))
        if brief["verdict"] == "regression":
            brief["quality_rejection_sha256"] = brief["replay_sha256"]
    with args.out.open("x", encoding="utf-8") as dst:
        json.dump(data, dst, allow_nan=False)
    print(json.dumps(brief, indent=2, allow_nan=False))

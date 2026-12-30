"""Resume a selected cover from reviewed, local adaptation evidence. Never import model code."""

from __future__ import annotations

import argparse
import ast
from datetime import date
import hashlib
import inspect
import json
from pathlib import Path
import re

from switch_cost import _day, _unique
from switch_space import estimate
import switch_state_trace as state_trace
import switch_upstream
from switch_trial import digest, require
from validate_monkeypatch_package import digest as check_digest


def request(case, result, catalog, *, layout=None):
    """No reviewed=true shortcut. Recompute the work order on every invocation."""
    return dict(
        schema="switch-integration-request/v1",
        **({"synthetic": True} if case.get("synthetic") else {}),
        case_sha256=digest(case),
        source_sha256=result["source_sha256"],
        target_sha256=result["target_sha256"],
        weight_index_sha256=case["model"]["weight_index_sha256"],
        **(
            {"checkpoints_sha256": result["checkpoints"]["pair_sha256"]}
            if "checkpoints" in result
            else {}
        ),
        baseline_sha256=digest(case["baseline"]),
        catalog_sha256=result["catalog_sha256"],
        selected=result["selected"],
        **switch_upstream.freeze(result["selected"], catalog),
        removed=result["removed"],
        layers=case["model"]["structure"]["num_hidden_layers"],
        **({"state_probe": state_trace.freeze(case, layout)} if "state_probe" in case else {}),
        resumable=not result["removed"]
        and any(x["mode"] == "adapt" for x in result["selected"])
        and all(
            x["mode"] == "reuse"
            or (
                x["mode"] == "adapt"
                and catalog["options"][x["name"]].get("kind")
                in (None, "configuration", "interface")
            )
            for x in result["selected"]
        ),
    )


def _read(root, name):
    """Use only flat local artifacts. In particular no paths from review data are executed."""
    require(
        isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,126}", name),
        "invalid artifact name",
    )
    path = root / name
    require(
        not path.is_symlink()
        and path.resolve().parent == root
        and path.is_file()
        and 0 < path.stat().st_size <= 16 * 1024**2,
        "invalid integration artifact",
    )
    return path.read_bytes()


def _load(root, name):
    row = json.loads(_read(root, name).decode("utf-8-sig"), object_pairs_hook=_unique)
    require(isinstance(row, dict), "expected integration object")
    return row


def _call(root, spec):
    """Check a concrete unbound call against a plain function or method without importing it."""
    require(
        isinstance(spec, dict)
        and set(spec) == {"file", "source_sha256", "symbol", "positional", "keywords"}
        and isinstance(spec["file"], str)
        and spec["file"].endswith(".py"),
        "invalid interface record",
    )
    source = _read(root, spec["file"])
    require(hashlib.sha256(source).hexdigest() == spec["source_sha256"], "changed framework source")
    tree = ast.parse(source.decode("utf-8-sig"))
    require(isinstance(spec["symbol"], str), "missing interface symbol")
    path = spec["symbol"].split(".")
    require(len(path) in (1, 2) and all(k.isidentifier() for k in path), "invalid interface symbol")
    for i, key in enumerate(path):
        defs = [n for n in tree.body if getattr(n, "name", None) == key]
        cls = ast.FunctionDef if i == len(path) - 1 else ast.ClassDef
        require(
            len(defs) == 1
            and isinstance(defs[0], cls)
            and (not defs[0].decorator_list or switch_upstream.recognized(spec)),
            "ambiguous or unsupported interface",
        )
        require(
            not any(
                isinstance(n, ast.Name) and n.id == key and isinstance(n.ctx, (ast.Store, ast.Del))
                for stmt in tree.body
                for n in ast.walk(stmt)
            )
            and not any(
                isinstance(n, ast.alias) and (n.asname or n.name.split(".")[0]) == key
                for stmt in tree.body
                for n in ast.walk(stmt)
            ),
            "shadowed interface",
        )
        if i == 0 and len(path) == 2:
            require(
                not any(
                    isinstance(n, ast.Attribute)
                    and n.attr == path[1]
                    and isinstance(n.ctx, (ast.Store, ast.Del))
                    and isinstance(n.value, ast.Name)
                    and n.value.id == path[0]
                    for n in ast.walk(tree)
                ),
                "reassigned interface method",
            )
        tree = defs[0]
    params = []
    arg = inspect.Parameter
    args = tree.args
    positional = args.posonlyargs + args.args
    for i, a in enumerate(positional):
        kind = arg.POSITIONAL_ONLY if i < len(args.posonlyargs) else arg.POSITIONAL_OR_KEYWORD
        default = arg.empty if i < len(positional) - len(args.defaults) else None
        params.append(arg(a.arg, kind, default=default))
    if args.vararg:
        params.append(arg(args.vararg.arg, arg.VAR_POSITIONAL))
    for a, default in zip(args.kwonlyargs, args.kw_defaults):
        params.append(arg(a.arg, arg.KEYWORD_ONLY, default=arg.empty if default is None else None))
    if args.kwarg:
        params.append(arg(args.kwarg.arg, arg.VAR_KEYWORD))
    n, keys = spec["positional"], spec["keywords"]
    require(
        type(n) is int
        and 0 <= n <= 256
        and isinstance(keys, list)
        and all(isinstance(k, str) and k.isidentifier() for k in keys)
        and len(set(keys)) == len(keys) <= 256,
        "invalid interface call",
    )
    inspect.Signature(params).bind(*([None] * n), **dict.fromkeys(keys))


def _pair(root, work, record, case):
    """Compare short deterministic target probes. This does not certify task quality."""
    ids = set()
    states = []
    seen = set()
    traces = []
    if "state_probe" not in work:
        require(
            record["scope"] == "offline"
            and "state_probe" not in case
            and not any(
                (root / name).exists() for name in ("native.trace.json", "adapted.trace.json")
            ),
            "need a frozen per-layer trace for service integration",
        )
    for arm in ("native", "adapted"):
        row = _load(root, arm + ".json")
        if "state_probe" in work:
            trace = _load(root, arm + ".trace.json")
            reconstructed = state_trace.summarize(
                trace, work, case, arm, digest([record["active"], record["checks"]]), seen
            )
            require(digest(row) == digest(reconstructed), "changed per-step trace or summary")
            traces.append(trace)
        fields = {
            "arm",
            "request_sha256",
            "scope",
            "runtime_sha256",
            "input_sha256",
            "run_sha256",
            "stages",
        }
        if arm == "adapted":
            fields.add("binding_sha256")
            require(
                row.get("binding_sha256") == digest([record["active"], record["checks"]]),
                "probe is not for the active implementation",
            )
        require(
            digest(row) == check_digest(record[arm + "_sha256"], arm)
            and set(row) == fields
            and row["arm"] == arm
            and row["request_sha256"] == digest(work)
            and row["scope"] == record["scope"]
            and row["input_sha256"] == check_digest(record["input_sha256"], "probe input"),
            "unbound integration probe",
        )
        check_digest(row["runtime_sha256"], "probe runtime")
        require(row["runtime_sha256"] == record["runtime_sha256"], "different runtime")
        ids.add(check_digest(row["run_sha256"], "probe run"))
        phases = row["stages"]
        require(
            isinstance(phases, dict) and set(phases) == {"prefill", "decode"}, "missing probe phase"
        )
        observations = set()
        for stage in phases.values():
            require(
                isinstance(stage, dict)
                and set(stage) == {"output_sha256", "layers"}
                and isinstance(stage["layers"], list)
                and len(stage["layers"]) == work["layers"],
                "incomplete probe states",
            )
            observations.add(check_digest(stage["output_sha256"], "short output"))
            for value in stage["layers"]:
                observations.add(check_digest(value, "layer state"))
        require(len(observations) == 2 * (work["layers"] + 1), "repeated probe evidence")
        states.append(digest(phases))
    if traces:
        require(
            traces[0]["schema"] == traces[1]["schema"]
            and traces[0]["producer_sha256"] == traces[1]["producer_sha256"],
            "different probe producers",
        )
        change = state_trace.difference(*(t["runs"][0]["steps"] for t in traces))
        require(not change, f"first adapted state mismatch {change}")
        if traces[0]["schema"] == state_trace.PAGED_SCHEMA:
            state_trace.check_ranks(_load(root, "service-observation.json"), traces, case)
    require(len(ids) == 2 and states[0] == states[1], "reused run or different target states")
    return states[0]


def preflight(root, work, case, record):
    """Verify the requested target and bindings before either inference arm runs."""
    require(work["resumable"], "new components and removals require separate review")
    require(
        work["schema"] == "switch-integration-request/v1"
        and work["case_sha256"] == digest(case)
        and work["weight_index_sha256"] == case["model"]["weight_index_sha256"]
        and work["target_sha256"] == case["model"]["config_sha256"]
        and work.get("checkpoints_sha256")
        == (digest(case["checkpoints"]) if "checkpoints" in case else None)
        and work.get("synthetic", False) is case.get("synthetic", False)
        and work["baseline_sha256"] == digest(case["baseline"])
        and work["layers"] == case["model"]["structure"]["num_hidden_layers"],
        "different case",
    )
    require(estimate(case, case["baseline"])["feasible"], "infeasible adapted configuration")
    if "state_probe" in work or "state_probe" in case:
        require(
            "state_probe" in work
            and "state_probe" in case
            and digest(work["state_probe"])
            == digest(state_trace.freeze(case, work["state_probe"]["layer_types"])),
            "different state contract",
        )
    _check_bindings(root, work, record)


def _validate(root, work, case, record):
    preflight(root, work, case, record)
    require(
        set(record)
        == {
            "schema",
            "scope",
            "author",
            "request_sha256",
            "runtime_sha256",
            "active",
            "checks",
            "input_sha256",
            "native_sha256",
            "adapted_sha256",
        }
        and record["schema"] == "switch-integration/v1"
        and isinstance(record["author"], str)
        and re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,95}", record["author"])
        and record["scope"] in ("offline", "service")
        and record["request_sha256"] == digest(work),
        "integration request drift",
    )
    check_digest(record["runtime_sha256"], "adapted runtime")
    return dict(
        scope=record["scope"],
        runtime_sha256=record["runtime_sha256"],
        result_sha256=digest(record),
        binding_sha256=digest([record["active"], record["checks"]]),
        states_sha256=_pair(root, work, record, case),
        resolved=sorted(record["checks"]),
    )


def _check_bindings(root, work, record):
    if "upstream_interfaces" in work:
        expected = switch_upstream.bindings(work)
        require(
            digest(record["checks"]) == digest(expected["checks"]),
            "changed source or upstream role",
        )
    if (root / "bindings.json").exists():
        require(
            digest(_load(root, "bindings.json"))
            == digest({k: record[k] for k in ("active", "checks")}),
            "changed binding inputs",
        )
    expected = {item["name"]: item for item in work["selected"] if item["mode"] == "adapt"}
    checks = record["checks"]
    require(
        expected
        and isinstance(checks, dict)
        and set(checks) == set(expected)
        and isinstance(record["active"], list)
        and sorted(record["active"]) == sorted(x["name"] for x in work["selected"]),
        "active cover or work items differ",
    )
    for name, item in expected.items():
        check = checks[name]
        require(isinstance(check, dict) and check["covers"] == item["covers"], "wrong components")
        if item["route"] == "configuration":
            require(
                set(check) == {"delivery", "covers", "settings"}
                and check["delivery"] == "configuration"
                and digest(check["settings"]) == work["baseline_sha256"],
                "configuration drift",
            )
        else:
            require(
                item["route"] == "interface"
                and set(check) == {"delivery", "covers", "interfaces"}
                and check["delivery"] == "upstream"
                and isinstance(check["interfaces"], dict)
                and set(check["interfaces"]) == set(item["covers"]),
                "need upstream interface proof, local changes require monkeypatch review",
            )
            for spec in check["interfaces"].values():
                _call(root, spec)


def verify(folder, work, case):
    """Only existing configuration and upstream interface fits can take this return path."""
    root = Path(folder).resolve()
    record, review = _load(root, "result.json"), _load(root, "review.json")
    require(
        set(review) == {"schema", "reviewer", "state", "result_sha256", "reviewed_on", "review_by"}
        and review["schema"] == "switch-integration-review/v1"
        and review["result_sha256"] == digest(record)
        and review["state"] == "adopted"
        and _day(review["reviewed_on"]) <= date.today() <= _day(review["review_by"])
        and isinstance(review["reviewer"], str)
        and re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,95}", review["reviewer"])
        and review["reviewer"] != record["author"],
        "missing or stale independent review",
    )
    return dict(_validate(root, work, case, record), review_sha256=digest(review))


def prepare(folder, work, case, author):
    """Pack existing local probes for independent review. Never invent or approve evidence."""
    root = Path(folder).resolve()
    require(not (root / "review.json").exists(), "review already present")
    active = _load(root, "bindings.json")
    native, adapted = (_load(root, arm + ".json") for arm in ("native", "adapted"))
    record = dict(
        schema="switch-integration/v1",
        author=author,
        request_sha256=digest(work),
        runtime_sha256=adapted["runtime_sha256"],
        scope=adapted["scope"],
        active=active["active"],
        checks=active["checks"],
        input_sha256=native["input_sha256"],
        native_sha256=digest(native),
        adapted_sha256=digest(adapted),
    )
    summary = _validate(root, work, case, record)
    with (root / "result.json").open("x", encoding="utf-8") as out:
        json.dump(record, out, sort_keys=True, allow_nan=False, indent=2)
    return dict(
        summary,
        action="independent_review_required",
        device_requested=False,
        deployment_permitted=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="Check existing probes and prepare result.json for review"
    )
    cli.add_argument("case", type=Path)
    cli.add_argument("request", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--author", required=True)
    args = cli.parse_args()
    data = [
        json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
        for path in (args.request, args.case)
    ]
    print(json.dumps(prepare(args.folder, *data, args.author), indent=2))

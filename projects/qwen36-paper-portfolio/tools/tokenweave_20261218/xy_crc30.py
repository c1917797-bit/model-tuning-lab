"""Run a fixed list of XY projection sources through CANNBot's standalone CRC.

Linux, inside the caller's device admission. No LLM, role CLI or network
service is used. The pinned project evaluator owns the numerical checks and
the device timer. The CRC score only concerns the supplied operator cases.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

KERNEL = "xy_linear30.py"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_new(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


def pin(directory):
    entries = list(directory.iterdir())
    kernel = directory / KERNEL
    require(entries == [kernel] and not kernel.is_symlink() and kernel.is_file(),
            f"expected only {KERNEL} in {directory}")
    return digest(kernel)


class LocalPinnedRoles:
    """Supply one reviewed implementation per cycle, in the frozen order."""

    def __init__(self, root, paths, case_ids):
        self.root = root
        self.cases = list(case_ids)
        self.sources = [(p, pin(p)) for p in paths]
        require(len(self.sources) >= 2 and
                len({h for _, h in self.sources}) == len(self.sources),
                "expected distinct baseline and candidate sources")

    def role(self, name, workspace, extra):
        require(name in ("explore", "implement"), "unexpected CRC role")
        parent = workspace.parent
        number = int(parent.name.removeprefix("cycle-"))
        require(0 < number < len(self.sources)
                and parent == self.root / "optimization" / f"cycle-{number}"
                and not workspace.is_symlink() and workspace.resolve() == workspace,
                "unexpected CRC workspace")
        src, h = self.sources[number]
        require(pin(src) == h, "candidate source changed")
        idea = dict(id=f"xy-{number}-{h}", title="Measure a pinned XY projection",
                    affected_case_ids=self.cases, source_sha256=h)
        record = dict(role=name, cycle=number, source_sha256=h,
                      mode="local_fixed_list", external_agent=False)
        if name == "explore":
            stage = json.loads(extra)["stage"]
            require(stage == workspace.name, "stage directory mismatch")
            record["stage"] = stage
            write_new(workspace / "handoff.json", dict(ideas=[idea]))
        else:
            require(workspace.name == "source", "unexpected implementation path")
            contract = parent / "crc-selected-contract.json"
            selected = json.loads(contract.read_bytes())
            require(selected["idea"] == idea and
                    selected["selection"]["selected_idea_id"] == idea["id"],
                    "CRC selected a different source")
            record["contract_sha256"] = digest(contract)
            before = pin(workspace)
            require(before in {prev for _, prev in self.sources[:number]},
                    "workspace did not start from a pinned ancestor")
            data = (src / KERNEL).read_bytes()
            require(sha256(data).hexdigest() == h, "candidate changed while reading")
            (workspace / KERNEL).write_bytes(data)
            require(pin(workspace) == h, "copied source hash mismatch")
            record["parent_sha256"] = before
        log = self.root / "local_roles" / f"{number}-{name}"
        log.mkdir(parents=True, exist_ok=False)
        write_new(log / "local-role.json", record)
        # No model invocation, so there is no token usage sample to report.
        # The official reader accepts null with max_codex_tokens=0.
        write_new(log / "agent_usage.json", None)
        return log


def parse_args(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("plugin", "campaign", "source", "reference", "profile", "root"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--candidate", type=Path, action="append", required=True)
    cli.add_argument("--check", action="store_true", help="validate inputs without a device")
    a = cli.parse_args(argv)
    for p in [a.plugin, a.campaign, a.source, *a.candidate, a.reference, a.profile, a.root]:
        require(p.is_absolute() and not p.is_symlink() and
                p.resolve(strict=p != a.root) == p, f"expected canonical absolute path: {p}")
    require(not a.root.exists() or (a.root.is_dir() and not any(a.root.iterdir())),
            "choose a fresh or empty run root to preserve existing evidence")
    for p in [a.plugin, a.source, *a.candidate]:
        require(not a.root.is_relative_to(p), "run root must be outside source trees")
    return a


def run(a):
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(a.plugin), str(a.plugin / "evo_optimization" / "src")]
    from campaign_foundation.config import StandaloneConfig, load_optimization_campaign
    from campaign_foundation.staged import OptimizationConfig, StagedOptimization, verify_result
    from campaign_foundation.staged_plans import read_reference
    from campaign_foundation.standalone_steps import StandaloneSteps
    from campaign_foundation.state import Campaign
    from campaign_foundation.report import validate_success_report
    from cost_model.contracts import read_campaign
    from cost_model.profile import Profile

    for name, mod in list(sys.modules.items()):
        if name.split(".")[0] in ("campaign_foundation", "cost_model"):
            require(Path(mod.__file__).resolve().is_relative_to(a.plugin),
                    f"unexpected module origin: {name}")
    cfg = load_optimization_campaign(a.campaign)
    require(isinstance(cfg, StandaloneConfig) and cfg.dsl == "triton",
            "expected the pinned standalone Triton campaign")
    cfg.verify_sources()
    n = len(a.candidate)
    require(cfg.max_candidates >= 1 + n and cfg.max_cycles >= 1 + n,
            "campaign budget does not cover the supplied list")
    paths = [a.source, *a.candidate]
    roles = LocalPinnedRoles(a.root, paths, cfg.case_ids)
    ref = json.loads(a.reference.read_bytes())
    read_reference(ref, read_campaign(a.campaign))
    require(ref["reference"] == [] and ref["source"]["files_sha256"] ==
            {KERNEL: roles.sources[0][1]}, "unbound Triton reference")
    require(Profile.load(a.profile).device.soc == cfg.soc, "device profile does not match SoC")
    options = a.plugin / "config" / "optimization.json"
    settings = replace(OptimizationConfig.load(options), max_cycles=n, max_codex_tokens=0,
                       selection_policy="measurement", device_profile_cases=0,
                       convergence_cycles=0, architecture_on_plateau=False,
                       max_implementation_repairs=0, profiled_alternative=None)
    files = [Path(__file__).resolve(), a.campaign, Path(cfg.adapter), a.reference,
             a.profile, options, *(p / KERNEL for p in paths)]
    inputs = dict(mode="local_fixed_list", external_agent=False, case_ids=roles.cases,
                  source_order=[str(p) for p in paths], plugin=str(a.plugin),
                  files={str(p): digest(p) for p in files})
    if a.check:
        return inputs
    require(sys.platform == "linux", "only check mode is supported outside Linux")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    a.root.mkdir(parents=True, exist_ok=True)
    write_new(a.root / "xy-inputs.json", inputs)
    c = Campaign(a.root, cfg)
    runner = StagedOptimization(c, a.campaign, settings, a.reference, a.profile, a.source,
                                adapter=roles)
    require(runner.config.code_first and runner.adapter is roles and
            runner.profiled_alternative is None and
            isinstance(runner.steps_factory("check"), StandaloneSteps),
            "this plugin lacks local code-first standalone execution")
    result = runner.run()
    require(result == verify_result(c, runner.result_path), "CRC publication failed verification")
    rows = c.candidates()
    for i, row in enumerate(rows):
        require(pin(Path(row["snapshot"])) == roles.sources[i][1], "snapshot drift")
        if row["state"] == "succeeded":
            require(validate_success_report(Path(row["report"]), cfg) == row["score"],
                    "candidate report disagrees with CRC")
    require(inputs["files"] == {str(p): digest(p) for p in files}, "pinned inputs changed")
    summary = dict(mode=inputs["mode"], external_agent=False,
                   verified_publication=digest(runner.result_path), result=result,
                   candidates=rows, requested=n, submitted=len(rows) - 1,
                   winner_is_baseline=result["candidate"] == rows[0]["id"])
    write_new(a.root / "xy-summary.json", summary)
    return summary


if __name__ == "__main__":
    args = parse_args()
    try:
        summary = run(args)
    except Exception as exc:
        if not args.check and (args.root / "xy-inputs.json").is_file():
            write_new(args.root / "xy-failure.json",
                      dict(error_type=type(exc).__name__, detail=str(exc)))
        raise
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    if not args.check and (summary["submitted"] != summary["requested"] or
                           any(r["state"] != "succeeded" for r in summary["candidates"])):
        raise SystemExit(2)

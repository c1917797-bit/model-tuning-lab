"""Link declared profiler exports to the actual ranked steps of a private profiling pass."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import switch_query_rewrite as workload
import switch_rewrite_chain as chain
import switch_rewrite_allocation as allocation
import switch_rewrite_sites as sites
import switch_rewrite_clock as clock
import switch_rewrite_diagnosis as diagnosis
import switch_rewrite_export as exporter
import switch_rewrite_exposure as exposure
import switch_rewrite_metrics as metrics
import switch_rewrite_probe as probe
import switch_rewrite_profile_series as series
import switch_rewrite_separation as separation
from switch_trial import digest, require

PIN = "rewrite_profile_sha256"


def _aligned(group, raw, audits, index, record=None, *, tracker=None, memory=None):
    ranks = group["execution"]["ranks"]
    aligned = []
    signatures = []
    devices = []
    metadata = {}
    positions = {}
    uncertainty = 0
    for rank in ranks:
        r = rank["rank"]
        audit = audits[r][index]
        batches = audit["events"]
        require(all(batches), "active execution step without a device task")
        for step, (ids, events) in enumerate(zip(audit["indices"], batches)):
            for ordinal, (idx, (start, end, family, label)) in enumerate(zip(ids, events)):
                meta = raw["metadata"][r][idx]
                signatures.append((family, label, r, meta))
                if record is not None:
                    metadata[f"d{r}_{idx}"] = meta
                    if tracker:
                        positions[f"d{r}_{idx}"] = (len(signatures) - 1, r, step, ordinal)
                    devices.append(
                        dict(
                            id=f"d{r}_{idx}",
                            rank=r,
                            step=step,
                            kind=diagnosis.FAMILIES.get(family, "unknown"),
                            start_ns=start,
                            end_ns=end,
                            error_ns=audit["max_endpoint_error_ns"],
                            label=meta["canonical_label"],
                        )
                    )
            # Each uncertain interval can shift two boundaries. This is a
            # conservative error bound on any single union or exclusive bucket.
            uncertainty += 2 * len(events) * audit["max_endpoint_error_ns"]
        aligned.append([list(events) for events in batches] if tracker else batches)
    result = dict(signatures=signatures, uncertainty_ns=uncertainty)
    if record is not None:
        evidence = record.copy()
        if tracker:
            require("site_calls" in evidence, "missing runtime site log")
            calls = evidence.pop("site_calls")
        if memory:
            require("allocation_waits" in evidence, "missing allocation log")
            waits = evidence.pop("allocation_waits")
            result["allocations"] = allocation.verify(group, devices, evidence, waits, **memory)
        if tracker:
            # Validate the original graph first. Only the diagnostic view may group
            # explicitly associated task segments into a logical source operation.
            chain.host.build(group, devices, evidence)
            result["sites"], ids = tracker.verify(group, evidence, devices, metadata, calls)
            result["site_coverage"] = sites.coverage(group, result["sites"])
            for key in ids:
                i, r, step, ordinal = positions[key]
                start, end, family, _ = aligned[r][step][ordinal]
                aligned[r][step][ordinal] = (start, end, family, sites.LABEL)
                signatures[i] = (
                    family,
                    sites.LABEL,
                    r,
                    dict(metadata[key], canonical_label=sites.LABEL),
                )
                devices[i]["label"] = sites.LABEL
        result["chain"] = chain.analyze(
            group, devices, evidence, uncertainty, waits=result.get("allocations", ())
        )
    result["view"] = exposure.analyze(group, aligned)
    return result


class Replay:
    """Verify every activation before advancing, including warmups and tail groups."""

    def __init__(self, req, root, *, model_path=None):
        self.pin = probe.check(req)
        self.root = root
        self.req = req
        self.plan = req["plan"]
        self.tracker = sites.Sites(req["site"], model_path) if req["site"] else None
        self.state = metrics._prepare(self.plan, metrics.CONTROL, "batches", None)
        self.samples = defaultdict(list)
        self.files = set()
        self.routes = {}
        self.charges = []
        self.closed = 0
        self.outstanding = req["quoted_ns"]
        self.previous = 0
        self.history = None

    def bind_history(self, history):
        require(history.request == self.pin and not self.charges, "different profile history")
        self.history = history
        self.previous = history.paid
        self.state["seen"].update(history.seen)

    def affordable(self):
        return self.previous + sum(self.charges) + self.outstanding <= self.req["limit_ns"]

    def add(self, cell, repeat, name, row):
        require(self.affordable(), "insufficient remaining profiling budget")
        metrics._fields(row, "arm export started_ns released_ns")
        arm = row["arm"]
        run = metrics._run_arm(self.plan, cell, arm, name, self.state, purpose="msprof")
        start, end = row["started_ns"], row["released_ns"]
        require(
            metrics._nat(start, 0)
            and metrics._nat(end)
            and self.closed <= start <= arm["groups"][0]["start_ns"]
            and self.state["end"] <= end,
            "overlapping or incomplete profiling activation",
        )
        self.closed = end
        require(
            not (run["empty"] or run["at_limit"] or run["output_mismatches"])
            and run["finish_counts"]["stop"] == run["requests"],
            "invalid or drifting profile outputs",
        )
        spec = row["export"]
        linked = self.req["host_events"]
        metrics._fields(
            spec,
            "sample_sha256 activation_sha256 files clocks" + (" dependencies" if linked else ""),
        )
        require(
            all(spec[k] == arm[k] for k in ("activation_sha256", "sample_sha256")),
            "profile bound to different activation",
        )
        clocks = spec["clocks"]
        devices = self.plan["arms"][name]["devices"]
        metrics._array(clocks, devices)
        raw = exporter.load(self.root, spec["files"])
        require(
            len(raw["timelines"]) == devices
            and raw["synthetic"] == (self.plan["scope"] == "fixture"),
            "different profile scope or rank count",
        )
        # Export paths can rotate. The local device-to-rank mapping must
        # stay fixed for a given treatment, including idle replicas.
        mapping = {}
        for f in spec["files"]:
            if any(not d["idle"] for d in f["devices"]):
                require(f["sha256"] not in self.files, "active export reused")
                self.files.add(f["sha256"])
            for d in f["devices"]:
                mapping[d["rank"]] = d["device"]
        require(self.routes.setdefault(name, mapping) == mapping, "rank device assignment changed")
        windows = [(g["start_ns"], max(r["end_ns"] for r in g["requests"])) for g in arm["groups"]]
        audits = []
        for r, model in enumerate(clocks):
            per_rank = [
                (g["execution"]["ranks"][r]["steps"], w) for g, w in zip(arm["groups"], windows)
            ]
            audits.append(clock.audit_groups(per_rank, raw["timelines"][r], model))
        records = (
            chain.records(spec, len(windows), raw["synthetic"]) if linked else [None] * len(windows)
        )
        memory = None
        if self.req["allocations"]:
            gib = self.plan["preflight"]["profiles"]["new"]["hardware"]["hbm_gib"]
            memory = dict(peak_bytes=arm["peak_bytes"], capacity_bytes=int(gib * 2**30))
            require(
                max(arm["peak_bytes"]) <= memory["capacity_bytes"], "peak exceeds hardware capacity"
            )
        last = {}
        for j, group in enumerate(arm["groups"]):
            part = "batches" if j < len(cell["indices"]["batches"]) else "coverage"
            if linked:
                require(type(records[j]) is dict, "missing host group")
            aligned = _aligned(
                group, raw, audits, j, records[j], tracker=self.tracker, memory=memory
            )
            if memory:
                for w in sorted(records[j]["allocation_waits"], key=lambda w: w["sequence"]):
                    prev = last.get(w["rank"])
                    if prev:
                        require(
                            w["sequence"] > prev["retry_sequence"]
                            and (
                                w["sequence"] != prev["retry_sequence"] + 1
                                or w["live_bytes"] == prev["after_bytes"]
                            ),
                            "reused or inconsistent cross-group allocator records",
                        )
                    last[w["rank"]] = w
            if repeat >= self.plan["warmups"]:
                self.samples[part, cell["batch"], name].append(aligned)
        self.charges.append(max(cell["card_ns"][name], devices * (end - start)))
        self.outstanding -= cell["card_ns"][name]

    def result(self, bundle, *, sources=None, model_path=None):
        rows = {}
        for part in ("batches", "coverage"):
            rows[part] = []
            for cell in self.req["schedule"]:
                width = cell["batch"]
                arms = {n: diagnosis.summarize(self.samples[part, width, n]) for n in probe.ARMS}
                rows[part].append(
                    dict(
                        batch=width,
                        groups=cell["indices"][part],
                        arms=arms,
                        change=diagnosis.change(*(arms[n] for n in probe.ARMS)),
                    )
                )
        totals = {
            name: diagnosis.summarize(
                [s for b in metrics.WIDTHS for s in self.samples["batches", b, name]]
            )
            for name in probe.ARMS
        }
        mapped = diagnosis.sources(sources or [], totals[metrics.CONTROL], model_path)
        if self.tracker:
            require(totals[metrics.CONTROL]["runtime_sites"], "no measured native runtime site")
        paid = sum(self.charges)
        return dict(
            schema="switch-rewrite-msprof-report/v1",
            scope=self.plan["scope"],
            synthetic=self.plan["scope"] == "fixture",
            probe_sha256=self.pin,
            plan_sha256=digest(self.plan),
            bundle_sha256=digest(bundle),
            sampled=self.req["mode"],
            host_events_checked=self.req["host_events"],
            allocation_log_checked=self.req["allocations"],
            site_log_checked=self.tracker is not None,
            sections=rows,
            primary=totals,
            source_map=mapped,
            charged_floor_ns=paid,
            overrun_ns=max(0, paid - self.req["limit_ns"]),
            observed_activations=len(self.charges),
            performance_evidence=False,
            service_evidence=False,
            quality_evidence=False,
            lease_verified=False,
            device_requested=False,
            deployment_permitted=False,
        )


def replay(bundle, root, *, sources=None, model_path=None, executions=None):
    if executions is None:
        executions = separation.Executions()
    keys = "schema request records"
    if "journal" in bundle:
        keys += " journal"
        if "leases" in bundle:
            keys += " leases"
    metrics._fields(bundle, keys)
    require(bundle["schema"] == probe.BUNDLE, "wrong profiler evidence schema")
    req = bundle["request"]
    audit = Replay(req, Path(root), model_path=model_path)
    require(
        req["budget_sha256"] is not None or req["plan"]["scope"] == "fixture",
        "profile budget identity required",
    )
    require("journal" in bundle or req["budget_sha256"] is None, "profile journal required")
    closed = None
    if "journal" in bundle:
        closed = series.inspect(
            req,
            Path(root),
            records=bundle["records"],
            ledger=bundle.get("leases"),
            executions=executions,
        )
        require(
            closed["journal_sha256"] == digest(bundle["journal"]), "profile journal changed on disk"
        )
        audit.previous = closed["previous_charged_ns"]
    seq = list(probe.sequence(req))
    metrics._array(bundle["records"], len(seq))
    for (cell, repeat, name), row in zip(seq, bundle["records"]):
        audit.add(cell, repeat, name, row)
        executions.arm(row["arm"])
    report = audit.result(bundle, sources=sources, model_path=model_path)
    report["execution_fingerprints"] = executions.fingerprints()
    if closed is not None:
        for key in (
            "journal_sha256",
            "lease_ledger_sha256",
            "lease_verified",
            "lease_card_ns",
            "charged_floor_ns",
            "overrun_ns",
            "prefix_deficit_ns",
            "history_sha256",
            "attempt_sha256",
            "previous_attempts",
            "previous_charged_ns",
            "total_charged_ns",
            "total_lease_card_ns",
        ):
            report[key] = closed[key]
    return report


def profile(case, root, *, model_path=None):
    """Only a freshly replayed native profile can influence the next offline search."""
    folder = Path(root)
    bundle = workload._load(folder / probe.MANIFEST)
    require(digest(bundle) == case.get(PIN), "different rewrite profile bundle")
    data = replay(bundle, folder, model_path=model_path)
    return diagnosis.planning(case, bundle["request"]["plan"], data)


def main(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    pack = sub.add_parser("profile-plan")
    pack.add_argument("plan", type=Path)
    pack.add_argument("price", type=Path)
    pack.add_argument("--limit-ns", type=int, required=True)
    pack.add_argument("--overhead-ns", type=int, required=True)
    pack.add_argument("--mode", choices=("stratified", "all"), default="stratified")
    pack.add_argument(
        "--host-events",
        action="store_true",
        help="require correlated host dependencies on every activation",
    )
    pack.add_argument("--out", type=Path, required=True)
    pack.add_argument("--allocations", action="store_true")
    pack.add_argument("--runtime-site", choices=(sites.LABEL,))
    pack.add_argument("--model", type=Path)
    pack.add_argument("--budget-sha256")
    balance = sub.add_parser("profile-balance")
    balance.add_argument("request", type=Path)
    balance.add_argument("directory", type=Path)
    balance.add_argument("--clock-sha256", required=True)
    balance.add_argument("--out", type=Path, required=True)
    recover = sub.add_parser("profile-usage")
    recover.add_argument("request", type=Path)
    recover.add_argument("directory", type=Path)
    recover.add_argument("--leases", type=Path)
    recover.add_argument("--history-sha256")
    recover.add_argument(
        "--reviewed",
        action="store_true",
        help="verify the final failed pass review.json against its leases",
    )
    recover.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("profile")
    check.add_argument("directory", type=Path)
    check.add_argument("--sources", type=Path)
    check.add_argument("--model", type=Path)
    check.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    load = workload._load
    if args.action == "profile-plan":
        require(bool(args.runtime_site) == bool(args.model), "pair --runtime-site and --model")
        result = probe.request(
            load(args.plan),
            load(args.price),
            limit_ns=args.limit_ns,
            overhead_ns=args.overhead_ns,
            mode=args.mode,
            host_events=args.host_events,
            allocations=args.allocations,
            site=sites.freeze(args.runtime_site, args.model) if args.runtime_site else None,
            budget_sha256=args.budget_sha256,
            folder_sha256=series.directory_id(args.out.parent) if args.budget_sha256 else None,
        )
        brief = {
            k: result[k]
            for k in ("quoted_ns", "fits", "rounds", "mode", "host_events", "allocations", "site")
        }
        brief["request_sha256"] = digest(result)
        brief["groups_per_round_per_arm"] = sum(len(c["groups"]) for c in result["schedule"])
    elif args.action == "profile-balance":
        result = series.balance(load(args.request), args.directory, args.clock_sha256)
        brief = result
    elif args.action == "profile-usage":
        result = series.inspect(
            load(args.request),
            args.directory,
            ledger=load(args.leases) if args.leases else None,
            previous_sha256=args.history_sha256,
            reviewed=args.reviewed,
        )
        brief = result
    else:
        bundle = load(args.directory / probe.MANIFEST)
        result = replay(
            bundle,
            args.directory,
            sources=load(args.sources) if args.sources else None,
            model_path=args.model,
        )
        brief = {
            PIN: result["bundle_sha256"],
            "synthetic": result["synthetic"],
            "host_events_checked": result["host_events_checked"],
            "site_log_checked": result["site_log_checked"],
            "allocation_log_checked": result["allocation_log_checked"],
            "directions": {k: r["dominant"] for k, r in result["primary"].items()},
            "overrun_ns": result["overrun_ns"],
            "lease_verified": result["lease_verified"],
            "prefix_deficit_ns": result.get("prefix_deficit_ns", 0),
            "performance_evidence": False,
        }
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, indent=2)
    print(json.dumps(brief, allow_nan=False, indent=2))

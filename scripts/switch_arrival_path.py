"""Replay a separate offline host/device capture for a measured arrival-tail witness."""

import argparse
import json
from pathlib import Path

import switch_arrival_devices as devices
import switch_arrival_graph as graph
import switch_arrival_steps as steps
import switch_arrival_tail as tail
import switch_joint_evidence as evidence
import switch_joint_rank as rank
import switch_rewrite_chain as chain
import switch_rewrite_diagnosis as diagnosis
import switch_space
from switch_trial import digest, require, script_id

SCHEMA = "switch-arrival-path/v1"
KEYS = (
    "id",
    "prompt_sha256",
    "input_tokens",
    "arrival_ms",
    "cached_tokens",
    "tokens",
    "finish",
    "answer_sha256",
)


def local(path):
    p = Path(path)
    require(not str(p).startswith(("//", "\\\\")), "local input required")
    return p


def _schedule(batch):
    """Keep actual placement and step composition, never compare profiler wall clocks."""
    return [
        (
            r["rank"],
            r["replica"],
            r["stage"],
            r["lane"],
            r["inputs_sha256"],
            [s["slots"] for s in r["steps"]],
        )
        for r in batch["arrival_steps"]["ranks"]
    ]


class Audit:
    """One private profiler run. Revalidate every arm, including the excluded warmup."""

    def __init__(self, root, screen=None, ordinal=None, *, site=None, model_source=None):
        require((site is None) == (model_source is None), "need both site and local source")
        self.source = model_source
        self.site = site
        self.tracker = None
        if site is not None:
            import switch_rewrite_sites as sites

            self.tracker = sites.Sites(site, local(model_source))
        self.root = root
        self.screen = screen
        self.ordinal = ordinal
        self.paths = set()
        self.routes = {}
        self.synthetic = None
        self.results = {k: [] for k in tail.ARMS}
        self.warmup = {}

    def fresh(self):
        return Audit(self.root, site=self.site, model_source=self.source)

    def add(self, batch, arm, j):
        doc = batch["arrival_path"]
        require(
            type(doc) is dict
            and doc.keys()
            == set(
                "schema synthetic sample_id files clocks host device_deps first finishes".split()
            )
            | ({"site_calls"} if self.tracker else set())
            and doc["schema"] == SCHEMA
            and doc["sample_id"] == batch["sample_id"]
            and type(doc["synthetic"]) is bool
            and self.synthetic in (None, doc["synthetic"]),
            "different arrival profile or provenance",
        )
        self.synthetic = doc["synthetic"]
        current = steps._ordered(batch["requests"])
        if self.screen is not None:
            pair = self.screen["cells"][0]["pairs"][j]
            other = next(a for a in pair if batch["arm"] == a["arm"])
            original = steps._ordered(other["requests"])
            require(
                len(original) == len(current)
                and all(all(a[k] == b[k] for k in KEYS) for a, b in zip(original, current)),
                "different profiled arrival workload or output",
            )
            require(_schedule(batch) == _schedule(other), "different profiled arrival schedule")
        metadata = {} if self.tracker else None
        aligned = devices.align(
            batch,
            doc["files"],
            doc["clocks"],
            self.root,
            synthetic=self.synthetic,
            metadata=metadata,
        )
        route = {}
        for file in doc["files"]:
            path = file["path"].casefold()
            require(path not in self.paths, "reused arrival export")
            self.paths.add(path)
            for link in file["devices"]:
                route[link["rank"]] = link["device"]
        require(self.routes.setdefault(arm, route) == route, "arrival rank mapping drift")
        ordinal = self.ordinal if j else None
        projection = [] if self.tracker else None
        result = graph.analyze(batch, aligned, ordinal, projection=projection)
        if self.tracker:
            import switch_arrival_sites

            calls = switch_arrival_sites.project(
                self.tracker, batch, aligned, metadata, projection, result, ordinal
            )
            if not j:
                self.warmup[arm] = calls
        if ordinal is not None:
            row = current[ordinal]
            self.results[arm].append(
                dict(
                    chain=result,
                    client_ns=round(row["dispatch_ms"] * 1e6) - round(row["arrival_ms"] * 1e6),
                )
            )
            if self.tracker:
                self.results[arm][-1]["calls"] = calls


def _summarize(rows):
    result = chain.aggregate(rows)
    leaders = [chain.aggregate([s])["dominant"] for s in rows]
    if set(leaders) != {result["dominant"]}:
        result["dominant"] = "unknown"
    result["round_dominant"] = leaders
    result["client_wait_ns"] = [s["client_ns"] for s in rows]
    result["post_dispatch_ns"] = [s["chain"]["span_ns"] for s in rows]
    result["features"] = chain.features(dict(chain=result))
    return result


def _cache_alignment(request, screen, ordinal):
    """Compare measured work by paired request, including neighbours sharing the scheduler."""
    rounds = screen["cells"][0]["pairs"][1:]
    changed = swaps = mismatches = witness = 0
    for pair in rounds:
        # AB order alternates. The frozen traffic and references have already
        # been checked in each arm, along with its separate profiled copy.
        left, right = pair if pair[0]["arm"] == "control" else reversed(pair)
        a, b = (
            [row["cached_tokens"] for row in steps._ordered(batch["requests"])]
            for batch in (left, right)
        )
        require(len(a) == len(b), "different arrival cache cohort")
        n = sum(x != y for x, y in zip(a, b))
        if n:
            changed += 1
            swaps += sum(a) == sum(b)
            mismatches += n
            witness += a[ordinal] != b[ordinal]
    toggle = request["control"]["prefix_cache"] != request["treatment"]["prefix_cache"]
    reason = None
    if changed:
        reason = "prefix_cache_contrast" if toggle else "cache_distribution_changed"
    return dict(
        reason=reason,
        prefix_cache_changed=toggle,
        measured_rounds=len(rounds),
        mismatched_rounds=changed,
        redistributed_rounds=swaps,
        request_mismatches=mismatches,
        witness_mismatches=witness,
    )


def _change(arms, witness, samples):
    a, b = arms["control"], arms["treatment"]
    before, after = a["dominant"], b["dominant"]
    delta = chain.compare(a, b)
    pairs = [y - x for x, y in zip(a["post_dispatch_ns"], b["post_dispatch_ns"])]
    observed = witness["treatment"]["post_dispatch_ms"] - witness["control"]["post_dispatch_ms"]
    reproduced = observed > 0 and all(x > 0 for x in pairs)
    known = "unknown" not in (before, after)
    # A shift between families can leave the entire latency increase in
    # unobserved gaps. Require growth of the chain and the proposed family
    # on every matched repeat, allowing for clocks and missing baseline time.
    chains, growth = [], []
    for left, right in zip(samples["control"], samples["treatment"]):
        x, y = left["chain"], right["chain"]
        chains.append(y["critical_ns"] - x["critical_ns"] - x["error_ns"] - y["error_ns"])
        growth.append(
            y["by_kind"].get(after, {}).get("lower_ns", 0)
            - x["by_kind"].get(after, {}).get("upper_ns", 0)
            - x["unattributed_upper_ns"]
        )
    review = reproduced and known and min(chains) > 0 and min(growth) > 0
    return dict(
        before=before,
        after=after,
        shift=(before != after if known else None),
        delta=delta,
        post_dispatch_delta_ns=pairs,
        critical_delta_lower_ns=chains,
        family_delta_lower_ns=growth if known else None,
        repeated_post_dispatch_regression=reproduced,
        review_axes=diagnosis.AXES[after] if review else [],
        action="review_settings" if review else "review_clocks_and_repeat",
        speedup_proven=False,
        causal=False,
        automatic_patch=False,
    )


def _next_search(case, decision, axes, previous=None):
    """Audit the optimizer's actual shortlist, without unblocking or reordering trials."""
    base = case["baseline"]

    def changes(cfg):
        return sorted(k for k in cfg.keys() | base.keys() if cfg.get(k) != base.get(k))

    available = [k for k in axes if any(v != base.get(k) for v in case["space"].get(k, []))]
    selected = []
    action = decision["action"]
    ranking = decision.get("ranking", []) if action == "screen" else []
    relevant = [r for r in ranking if set(axes).intersection(changes(r["settings"]))]
    status = "planner_stop"
    if action == "screen":
        request = decision["request"]
        require(
            ranking
            and request["candidate"] == ranking[0]["candidate"]
            and digest(request["treatment"]) == digest(ranking[0]["settings"])
            and digest(request["control"]) == digest(base),
            "different planned comparison",
        )
        selected = changes(request["treatment"])
        if set(axes).intersection(selected):
            status = "joint_change" if set(selected) - set(axes) else "axes_only"
        elif relevant:
            status = "ranked_but_not_selected"
        elif not available:
            status = "axes_not_open"
        else:
            status = "absent_from_shortlist"
    result = dict(
        status=status,
        planner_action=action,
        remaining_trials=decision["remaining"],
        remaining_card_ns=decision.get("screen_budget", {}).get("remaining_ns"),
        open_axes=available,
        selected_changes=selected,
        matched_axes=[k for k in axes if k in selected],
        ranked_matches=len(relevant),
        ranked_count=len(ranking),
        request_sha256=digest(decision["request"]) if action == "screen" else None,
        overrode_request=False,
        device_requested=False,
    )
    if previous is not None:
        from switch_arrival_guidance import changes, isolated

        result.update(
            reference="original_control",
            changes_from_profiled=changes(previous, request["treatment"]) if ranking else [],
            isolated_from_profiled=sum(isolated(previous, r["settings"], axes) for r in ranking),
        )
    return result


def replay(
    bundle,
    root,
    *,
    ledger=rank.ROOT,
    model_source=None,
    catalog=None,
    operator_out=None,
    guide_next=False,
    arrival_guidance=None,
):
    """Regenerate the timing decision first. Only the screen may enter the optimizer."""
    required = set("case policy profile request screen instrumented".split())
    require(
        type(bundle) is dict
        and required <= bundle.keys() <= required | {"history", "before", "site"},
        "unexpected arrival replay fields",
    )
    require(
        ("site" in bundle) == (model_source is not None)
        and ("site" not in bundle or bundle["site"] is not None)
        and (catalog is None) == (operator_out is None)
        and (catalog is None or model_source is not None),
        "need paired local source and site, and both catalog and output to generate",
    )
    case, policy, profile, request, screen, instrumented = (
        bundle[k] for k in ("case", "policy", "profile", "request", "screen", "instrumented")
    )
    require("arrival_steps" in case and policy["scope"] == "offline", "need offline arrival steps")
    history = bundle.get("history", [])
    require(type(history) is list, "invalid screen history")
    require(type(guide_next) is bool, "invalid guidance switch")
    require(not guide_next or catalog is None, "separate planning from operator generation")
    space = switch_space.enumerate_space(case)
    planned = rank.plan(
        case,
        space,
        profile,
        policy,
        [*history, screen],
        root=ledger,
        before=bundle.get("before"),
        arrival_guidance=arrival_guidance,
    )
    require(digest(planned["requests"][-1]) == digest(request), "unscheduled profiling request")
    row = planned["observations"][-1]
    source = dict(step=len(history), instrumented=instrumented, root=root)
    if model_source is not None:
        source.update(site=bundle["site"], model_source=model_source)
    result = diagnose(
        case,
        policy,
        request,
        screen,
        row,
        set(planned["verified_ids"]),
        source,
        catalog=catalog,
        operator_out=operator_out,
    )
    diagnosis = digest(result) if guide_next else None
    result["bundle_sha256"] = digest(bundle)
    handoff = result.get("site_review", {}).get("handoff", {})
    if handoff.get("repeated_shift"):
        result["next_search"] = _next_search(
            case, planned["decision"], handoff["inspect_axes"], request["treatment"]
        )
    if guide_next:
        guided = rank.plan(
            case,
            space,
            profile,
            policy,
            [*history, screen],
            root=ledger,
            before=bundle.get("before"),
            arrival_guidance=[*(arrival_guidance or ()), source],
        )["decision"]
        if guided["action"] == "screen":
            require(
                guided["arrival_guidance"]["diagnosis_sha256"] == diagnosis,
                "profile changed while issuing next request",
            )
        result["guided"] = {
            k: guided[k]
            for k in (
                "action",
                "method",
                "request",
                "remaining",
                "arrival_guidance",
            )
            if k in guided
        }
    return result


def diagnose(case, policy, request, screen, row, seen, source, *, catalog=None, operator_out=None):
    """Recheck the capture against the scheduled step and its timed, verified witness."""
    root = local(source["root"])
    model_source = source.get("model_source")
    require(not row["hard_failures"] and "arrival_witness" in row, "need matched arrival answers")
    witness = row["arrival_witness"]
    audit = Audit(
        root, screen, witness["ordinal"], site=source.get("site"), model_source=model_source
    )
    profiled = evidence.verify(
        case, policy, request, source["instrumented"], seen, _profile_audit=audit
    )
    require(not profiled["hard_failures"], "invalid profiled outputs")
    arms = {arm: _summarize(samples) for arm, samples in audit.results.items()}
    scripts = {
        name: script_id("switch_" + name + ".py")
        for name in (
            "arrival_path",
            "arrival_graph",
            "arrival_devices",
            "arrival_steps",
            "arrival_tail",
            "joint_evidence",
            "joint_rank",
            "joint_contract",
            "arrival_capture",
            "rewrite_export",
            "rewrite_clock",
            "rewrite_host",
            "rewrite_chain",
            "rewrite_diagnosis",
            "rewrite_execution",
            "chain_bounds",
            "profile",
            "space",
            "trial",
        )
    }
    result = dict(
        schema="switch-arrival-path-review/v1",
        synthetic=audit.synthetic,
        scope="offline",
        case_sha256=digest(case),
        request_sha256=digest(request),
        screen_sha256=row["content_sha256"],
        profile_identity=profiled["evidence"],
        profile_sha256=profiled["content_sha256"],
        scripts=scripts,
        candidate=row["candidate"],
        workload=row["arrival_tail"]["worst"]["workload"],
        band=row["arrival_tail"]["worst"]["band"],
        witness=witness,
        cache_alignment=_cache_alignment(request, screen, witness["ordinal"]),
        screen_followup=tail.followup(row["arrival_tail"], witness),
        arms=arms,
        change=_change(arms, witness, audit.results),
        instrumented_arms_checked=2 * (policy["repeats"] + 1),
        timing_screen_pass=row["screening_pass"],
        diagnostic_only=True,
        performance_evidence=False,
        quality_evidence=False,
        service_training=False,
        device_requested=False,
        deployment_permitted=False,
    )
    if result["cache_alignment"]["reason"]:
        # The timed comparison still measures the whole treatment. A changed
        # amount of prefill work cannot isolate a configuration or operator.
        result["change"].update(review_axes=[], action="review_prefix_cache_distribution")
        if result["screen_followup"]:
            result["screen_followup"].update(focus="review_prefix_cache_distribution", axes=[])
    if audit.tracker:
        import switch_arrival_sites

        result["site_review"] = switch_arrival_sites.review(
            audit.results,
            result,
            local(model_source),
            catalog,
            local(operator_out) if operator_out is not None else None,
            warmup=audit.warmup,
        )
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--guide-next",
        action="store_true",
        help="plan one offline follow-up from the reverified profile",
    )
    cli.add_argument("--model-source", type=Path, help="trusted local Python source (read as text)")
    cli.add_argument("--catalog", type=Path, help="reviewed cover costs for offline generation")
    cli.add_argument(
        "--operator-out", type=Path, help="new directory for an eligible CPU candidate"
    )
    cli.add_argument("bundle", type=Path, help="local JSON with a screen and a fresh profiler pass")
    cli.add_argument(
        "--exports", required=True, type=Path, help="local pinned msprof CSV directory"
    )
    args = cli.parse_args(argv)
    try:
        data = json.loads(local(args.bundle).read_text(encoding="utf-8"))
        catalog = None
        if args.catalog is not None:
            catalog = json.loads(local(args.catalog).read_text(encoding="utf-8"))
        result = replay(
            data,
            args.exports,
            guide_next=args.guide_next,
            model_source=args.model_source,
            catalog=catalog,
            operator_out=args.operator_out,
        )
        print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        cli.error("Unable to verify private arrival receipts, dependencies or local exports.")

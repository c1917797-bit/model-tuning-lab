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


class Audit:
    """One private profiler run. Revalidate every arm, including the excluded warmup."""

    def __init__(self, root, screen=None, ordinal=None):
        self.root = root
        self.screen = screen
        self.ordinal = ordinal
        self.paths = set()
        self.routes = {}
        self.synthetic = None
        self.results = {k: [] for k in tail.ARMS}

    def fresh(self):
        return Audit(self.root)

    def add(self, batch, arm, j):
        doc = batch["arrival_path"]
        require(
            type(doc) is dict
            and doc.keys()
            == set(
                "schema synthetic sample_id files clocks host device_deps first finishes".split()
            )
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
        aligned = devices.align(
            batch, doc["files"], doc["clocks"], self.root, synthetic=self.synthetic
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
        result = graph.analyze(batch, aligned, ordinal)
        if ordinal is not None:
            row = current[ordinal]
            self.results[arm].append(
                dict(
                    chain=result,
                    client_ns=round(row["dispatch_ms"] * 1e6) - round(row["arrival_ms"] * 1e6),
                )
            )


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


def replay(bundle, root, *, ledger=rank.ROOT):
    """Regenerate the timing decision first. Only the screen may enter the optimizer."""
    required = set("case policy profile request screen instrumented".split())
    require(
        type(bundle) is dict and required <= bundle.keys() <= required | {"history", "before"},
        "unexpected arrival replay fields",
    )
    case, policy, profile, request, screen, instrumented = (
        bundle[k] for k in ("case", "policy", "profile", "request", "screen", "instrumented")
    )
    require("arrival_steps" in case and policy["scope"] == "offline", "need offline arrival steps")
    history = bundle.get("history", [])
    require(type(history) is list, "invalid screen history")
    planned = rank.plan(
        case,
        switch_space.enumerate_space(case),
        profile,
        policy,
        [*history, screen],
        root=ledger,
        before=bundle.get("before"),
    )
    require(digest(planned["requests"][-1]) == digest(request), "unscheduled profiling request")
    row = planned["observations"][-1]
    require(not row["hard_failures"] and "arrival_witness" in row, "need matched arrival answers")
    witness = row["arrival_witness"]
    audit = Audit(root, screen, witness["ordinal"])
    seen = set(planned["verified_ids"])
    profiled = evidence.verify(case, policy, request, instrumented, seen, _profile_audit=audit)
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
    return dict(
        schema="switch-arrival-path-review/v1",
        synthetic=audit.synthetic,
        scope="offline",
        case_sha256=digest(case),
        request_sha256=digest(request),
        bundle_sha256=digest(bundle),
        screen_sha256=row["content_sha256"],
        profile_sha256=profiled["content_sha256"],
        scripts=scripts,
        candidate=row["candidate"],
        workload=row["arrival_tail"]["worst"]["workload"],
        band=row["arrival_tail"]["worst"]["band"],
        witness=witness,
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


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path, help="local JSON with a screen and a fresh profiler pass")
    cli.add_argument(
        "--exports", required=True, type=Path, help="local pinned msprof CSV directory"
    )
    args = cli.parse_args(argv)
    try:
        require(not str(args.bundle).startswith(("//", "\\\\")), "local input required")
        data = json.loads(args.bundle.read_text(encoding="utf-8"))
        result = replay(data, args.exports)
        print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        cli.error("Unable to verify private arrival receipts, dependencies or local exports.")

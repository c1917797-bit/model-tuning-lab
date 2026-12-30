"""Profile-conditioned selection over feasible serving layouts. No device or model imports."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import math
from pathlib import Path
import switch_aux_trace as aux
import switch_calibration as gp
import switch_hypic
import switch_hypic_mix as mix
import switch_joint_evidence as evidence
import switch_memory
import switch_profile_feedback as feedback
import switch_profile_sync as sync
import switch_rebase
import switch_screen_budget
import switch_screen_prefix as prefix
import switch_screen_risk as risk
import switch_screen_usage
import switch_rewrite_separation as separation
import switch_speculation as spec
import switch_traffic as traffic
import switch_visual_tokens
from switch_planner import EFFICIENCY, search
from switch_target_update import calibrate
from switch_trial import digest, require
from switch_tuning import positive

ROOT = Path(__file__).resolve().parents[1]


class ForecastReplay:
    """Bounded numerical reuse within one replay or one caller-owned trial.

    Never cache decisions, requests, evidence checks, closures or ledger state.
    No disk format or module-global instance. A caller-owned trial may recheck
    its prefix before collection and again after each settlement.
    """

    def __init__(self):
        self.__entries = OrderedDict()
        self.hits = self.misses = 0

    @property
    def size(self):
        return len(self.__entries)

    def _score(self, solver, scope, batch, budget, x, y, q, params):
        # Price changes can be smaller than one ulp in the solver's seconds.
        # Commit to the exact ordered input, including the directed mask.
        identities = [
            (row["candidate"], budget.screen(row), budget.terminal(row))
            if budget
            else (row["candidate"], None, None)
            for row in batch
        ]
        key = solver, digest([scope, identities, x, y, q, params])
        if key in self.__entries:
            self.hits += 1
            self.__entries.move_to_end(key)
            return deepcopy(self.__entries[key])
        self.misses += 1
        result = solver(x, y, q, **params)
        # The caller subsequently attaches mutable calibration and audit data.
        self.__entries[key] = deepcopy(result)
        if len(self.__entries) > 128:
            self.__entries.popitem(last=False)
        return result


def encode(case, cfg, profile):
    """Interactions matter: adding one constant profile column cannot affect an RBF distance."""
    f = profile["features"]

    def log(k):
        return math.log2(1 + cfg[k])

    tp, dp, pp = (log(k) for k in ("tp", "dp", "pp"))
    graph = int(cfg["graph"] > 0)
    chunked = case.get("chunked_prefill", True)
    chunk = log("prefill_chunk") / 6 if chunked else 0
    width = log("max_num_batched_tokens") / 12
    vectors = [
        tp,
        dp,
        pp,
        log("batch") / 4,
        log("concurrency") / 4,
        log("max_model_len") / 12,
        log("max_num_seqs") / 4,
        width,
        log("kv_cache_gib") / 4,
        chunk,
        graph,
        log("graph") / 4,
        cfg["mtp"] / 2,
        cfg["gdn"],
        cfg["prefix_cache"],
        f["communication"] * tp,
        f["communication"] * dp,
        f["memory"] * log("kv_cache_gib"),
        f["gap"] * graph,
        f["compute"] * chunk,
        f["compute"] * cfg["gdn"],
        int("operator_sha256" in cfg) * (1 + f["compute"]),
    ]
    context = profile.get("attribution", {}).get("features", {})
    vectors.extend(
        (
            context.get("queue", 0) * log("batch"),
            context.get("launch", 0) * graph,
            context.get("compile", 0) * graph,
            context.get("capacity", 0) * log("kv_cache_gib"),
        )
    )
    for row in traffic.demand(case, cfg, packing=True):
        scale = math.sqrt(row["weight"])
        vectors.extend(
            [
                scale * row["hit"] * cfg["prefix_cache"],
                scale * math.log2(1 + row["load"]),
                scale * math.log2(1 + row["queue_p95_ms"]) / 10,
            ]
        )
        if "offered_dp_fill" in row:
            # At zero timeout all queue percentiles vanish, even on a burst.
            # Use layout interactions so the RBF distance can still change.
            vectors.extend(
                (
                    scale * (1 - row["offered_dp_fill"]),
                    scale
                    * math.log2(1 + row["offered_peak_tokens"] / cfg["max_num_batched_tokens"])
                    / 4,
                )
            )
    total = sum(w["weight"] for w in case["workloads"])
    visual = switch_visual_tokens.inspect(case)
    replay = switch_hypic.demand(case) if "hypic_replay" in case else None
    if "speculation" in case:
        signal = spec.signals(case, cfg)
        contrast = spec.compare(case, cfg, signal, spec.signals(case, case["baseline"]))
        vectors.extend(
            (
                signal["coverage"],
                math.tanh(signal["net_gain"]),
                math.log2(signal["effective_tokens"]) / 4,
                signal["workspace_bytes"] / (2**30 * case["hardware"]["hbm_gib"]),
            )
        )
    for i, w in enumerate(case["workloads"]):
        scale = math.sqrt(w["weight"] / total)
        if "speculation" in case:
            cell = contrast["cells"][i]
            vectors.extend((scale * cell["contrast"], scale * int(cell["known"])))
        pre = w["input_tokens"]
        dec = w["output_tokens"]
        rows = math.ceil(w["batch"] / cfg["dp"])
        if replay and mix.mixed(case):
            spec_row = case["hypic_replay"]["workloads"][i]
            vectors.extend(
                scale * x
                for x in mix.features(w, spec_row, cfg, replay["replay_tokens"][i], chunked)
            )
        elif replay:
            # A one-token width change can admit an entire additional suffix.
            # These are ideal packing bounds, never measured hits or savings.
            size = replay["replay_tokens"][i]
            width_tokens = cfg["max_num_batched_tokens"]
            slots = min(width_tokens // size, cfg["batch"], cfg["max_num_seqs"], rows)
            require(slots > 0, "cannot encode infeasible replay layout")
            vectors.extend(
                (scale * math.ceil(rows / slots) / rows, scale * slots * size / width_tokens)
            )
        if visual and visual[i]:
            v = visual[i]
            active = min(cfg["max_num_seqs"], cfg["concurrency"])
            if case.get("traffic") is None:
                active = min(active, w["batch"])
            vectors.extend(
                (
                    scale * math.log2(1 + rows * v["patches"] / cfg["max_num_batched_tokens"]) / 4,
                    scale * v["workspace_bytes"] * active / (2**30 * case["hardware"]["hbm_gib"]),
                )
            )
        vectors.extend(
            scale * x
            for x in (
                math.log2(1 + pre / cfg["prefill_chunk"]) / 4 if chunked else 0,
                math.log2(1 + rows * pre / cfg["max_num_batched_tokens"]) / 4,
                math.log2(1 + dec) * cfg["mtp"] / 12,
                math.log2(rows + 1) * tp * f["communication"] / 5,
                math.log2(pre + dec) * rows / (cfg["kv_cache_gib"] * 64),
                math.log2(rows + 1) * graph / 5,
                math.log2(dec + 1) * dp / 8,
            )
        )
    if profile.get("source") == "rewrite_msprof":
        from switch_rewrite_diagnosis import interactions

        vectors.extend(interactions(profile, cfg, chunked=chunked))
    return vectors


def priority(case, cfg, profile, estimate, *, baseline_estimate=None, ordered_lengths=None):
    """Explainable cold-start hypotheses, not predicted gains."""
    ref = case["baseline"]
    inactive = set() if case.get("chunked_prefill", True) else {"prefill_chunk"}
    changes = sorted(k for k in cfg if k not in inactive and ref.get(k) != cfg[k])
    layouts = {"dp", "tp", "pp"}
    mechanisms = len(set(changes) - layouts) + int(bool(set(changes) & layouts))
    f = profile["features"]
    ratio = math.log2(ref["tp"] / cfg["tp"])
    loads = case["workloads"]
    total = sum(w["weight"] for w in loads)
    decode = (
        sum(
            w["weight"] * w["output_tokens"] / (w["input_tokens"] + w["output_tokens"])
            for w in loads
        )
        / total
    )
    fill = sum(w["weight"] * min(1, w["batch"] / cfg["dp"]) for w in loads) / total

    def shift(key):
        return 0 if key in inactive else math.log2(cfg[key] / ref[key])

    context = profile.get("attribution", {}).get("features", {})
    offered = traffic.demand(case, cfg, packing=True)
    details = {}
    if case.get("traffic") is not None:
        fill = sum(row["weight"] * row["offered_dp_fill"] for row in offered)
        details["offered_packing"] = dict(
            dp_fill=fill,
            mean_peak_tokens=sum(row["weight"] * row["offered_peak_tokens"] for row in offered),
            measured=False,
        )
    draft = 0.0
    if "speculation" in case:
        current, control = (spec.signals(case, c) for c in (cfg, ref))
        details["speculation"] = current
        details["draft_comparison"] = spec.compare(case, cfg, current, control)
        draft = details["draft_comparison"]["score"]
    hints = {
        "operator_hotspot": 2 * profile["hotspots"][0]["exclusive_fraction"]
        if "operator_sha256" in cfg
        else 0,
        "unused_devices": -0.2 * (1 - estimate["devices"] / case["hardware"]["devices"]),
        "less_collective_work": f["communication"] * (ratio * fill - 0.45 * max(0, shift("pp"))),
        "compute_path": f["compute"]
        * (
            (cfg["gdn"] - ref["gdn"]) + 0.3 * (1 - decode) * shift("prefill_chunk") + decode * draft
        ),
        "memory_pressure": f["memory"]
        * (
            min(1, estimate["headroom_gib"] / case["hardware"]["hbm_gib"])
            - 0.4 * shift("prefill_chunk")
            - 0.2 * shift("max_num_batched_tokens")
        ),
        "dispatch_hypothesis": f["gap"]
        * (int(bool(cfg["graph"])) - int(bool(ref["graph"])) + 0.2 * shift("max_num_seqs")),
        "change_penalty": -0.12 * max(0, mechanisms - 1),
        "traffic": sum(
            r["weight"]
            * (
                r["hit"] * (cfg["prefix_cache"] - ref["prefix_cache"])
                - 0.25 * max(0, r["load"] - 1)
                - 0.05 * math.log2(1 + r["queue_p95_ms"])
            )
            for r in offered
        ),
        "host_and_capacity": (
            context.get("queue", 0) * shift("concurrency")
            + (context.get("launch", 0) - context.get("compile", 0)) * (cfg["graph"] - ref["graph"])
            - context.get("capacity", 0) * (shift("kv_cache_gib") + shift("max_num_seqs"))
        ),
    }
    if ordered_lengths is not None:
        skew = {p: sync.length_skew(ordered_lengths, cfg["dp"], p) for p in feedback.PHASES}
        details["replica_length_skew"] = skew
        if cfg["dp"] > ref["dp"] and hints["less_collective_work"] > 0:
            # Discount only the positive communication hypothesis. Keep the
            # independent traffic, affordability and admission checks unchanged.
            hints["less_collective_work"] *= 1 - (
                (1 - decode) * skew["prefill"] + decode * skew["decode"]
            )
    if profile.get("source") == "rewrite_msprof":
        # A DMA interval cannot establish a capacity stall. Unchanged memory
        # settings do not earn credit merely because the model fits in HBM.
        hints["memory_pressure"] = f["memory"] * (
            -0.4 * shift("prefill_chunk") - 0.2 * shift("max_num_batched_tokens")
        )
    if profile.get("source") == "rewrite_msprof" and "chain_context" in profile:
        host = profile["chain_context"]
        graph = cfg["graph"] - ref["graph"]
        if host.get("capacity"):
            shortfall = profile["allocation"]["max_shortfall_bytes"]
            require(shortfall > 0 and baseline_estimate is not None, "missing capacity comparison")
            delta = int((estimate["headroom_gib"] - baseline_estimate["headroom_gib"]) * 2**30)
            details["capacity_hypothesis"] = dict(
                estimated_extra_bytes=delta,
                observed_shortfall_bytes=shortfall,
                covers_observed_deficit=delta >= shortfall,
                proven=False,
            )
            # A change in modelled free space is a screening hypothesis, never an allocation guarantee.
            hints["capacity"] = host["capacity"] if delta >= shortfall else 0
        hints.update(
            # Opposing hypotheses: capture may reduce launches but increase compilation.
            launch=host["launch"] * graph,
            compile=-host["compile"] * graph,
            schedule=host["schedule"]
            * (0.3 * shift("prefill_chunk") + 0.2 * shift("max_num_batched_tokens")),
        )
    return dict(
        changes=changes,
        primary_mechanisms=mechanisms,
        hints=hints,
        heuristic=sum(hints.values()),
        **details,
    )


def prepare(case, space, profile, policy, *, root=ROOT, before=None):
    evidence.validate_policy(case, profile, policy)
    ordered_lengths = feedback.baseline_lengths(case, policy, profile)
    if "hypic_replay" in case:
        import switch_space

        require(
            digest(space) == digest(switch_space.enumerate_space(case)),
            "HYPIC replay search space drift",
        )
    spec.validate(case, before=before, policy=policy)
    held = switch_rebase.held(case, policy)
    if "cycle_vetoes" in policy:
        import switch_cycle_veto

        held.update(switch_cycle_veto.held(case, policy))
    pool, estimates = list(space["candidates"]), list(space["estimates"])
    if "operator_sha256" in policy:
        require(
            profile["dominant"] == "compute" and evidence.identity(policy["operator_sha256"]),
            "invalid operator treatment",
        )
        pool.append(dict(case["baseline"], operator_sha256=policy["operator_sha256"]))
        estimates.append(space["baseline_estimate"])
    targets = [evidence.memory_target(case, policy, profile, c) for c in pool]
    memory = switch_memory.recommend_many(
        targets, root=root, before=before, costs=[policy["cost"]] * len(pool), noise=policy["noise"]
    )
    links, target_vetoes, reviews = {}, {}, {}
    # A renewed review of the same target must preserve applicable failures,
    # even when borrowing gains from other models is disabled.
    if policy["scope"] == "service":
        import switch_joint_transfer

        links = switch_joint_transfer.priors(
            root,
            case,
            policy,
            profile,
            pool,
            before=before,
            _target_vetoes=target_vetoes,
            _reviews=reviews,
        )
    items = {}
    for cfg, est, m in zip(pool, estimates, memory):
        if policy["same_device_count"] and est["devices"] != space["baseline_estimate"]["devices"]:
            continue
        key = digest(cfg)
        if key in target_vetoes:
            previous = {r["id"] for r in m["evidence"]}
            vetoes = [r for r in target_vetoes[key] if r["id"] not in previous]
            if vetoes:
                m = dict(
                    m,
                    route="avoid",
                    evidence=m["evidence"] + vetoes,
                    reasons=[*m["reasons"], "reviewed failure on unchanged target implementation"],
                )
        if key in held:
            m = dict(m, route="avoid", reasons=[*m["reasons"], held[key]])
        items[key] = dict(
            candidate=key,
            settings=cfg,
            estimate=est,
            memory=m,
            transfer=links.get(key) if not m["evidence"] else None,
            **({"transfer_review": reviews[key]} if key in reviews else {}),
            **traffic.quote(case, cfg, policy["repeats"]),
            **priority(
                case,
                cfg,
                profile,
                est,
                baseline_estimate=space["baseline_estimate"],
                ordered_lengths=ordered_lengths,
            ),
        )
    require(
        len({digest(c) for c in pool}) == len(pool) == len(estimates),
        "duplicate or incomplete enumeration",
    )
    return items


def continuation_value(probability, floor, expected_seconds):
    """The same strict decision for the actual screen and the fee audit."""
    charge = floor * expected_seconds
    return 0.0 if math.isclose(probability, charge, rel_tol=1e-12) else probability - charge


def _graph(options, mask, budget):
    """Commit to all first trials, directed alternatives and exact reserves."""
    order = sorted(range(len(options)), key=lambda i: options[i]["candidate"])
    nodes = []
    for i in order:
        item = options[i]
        nodes.append(
            dict(
                candidate=item["candidate"],
                screen_ns=budget.screen(item) if budget else None,
                terminal_ns=budget.terminal(item) if budget else None,
                after_miss=[options[j]["candidate"] for j in order if mask[i][j]],
            )
        )
    return dict(
        scope="eligible_candidates",
        candidates=len(options),
        directed_edges=sum(map(sum, mask)),
        with_successor=sum(map(any, mask)),
        graph_sha256=digest(nodes),
    )


def select(
    case,
    items,
    profile,
    policy,
    rows,
    *,
    continuation_floor=None,
    gp_history=None,
    settlement=None,
    rewrite_recall=None,
    _numerics=None,
    _context=None,
    _forecasts=None,
    _guidance=None,
):
    require(_forecasts is None or type(_forecasts) is ForecastReplay, "invalid forecast replay")
    adaptive = evidence.adaptive_enabled(policy)
    full = evidence.full_lookahead_enabled(policy)
    enabled = policy.get("gp_calibration", False)
    require(type(enabled) is bool, "gp_calibration must be a boolean")
    if enabled and gp_history is None:
        gp_history = []
    state = None
    if gp_history is not None:
        require(
            len(gp_history) == len(rows)
            and all(
                t["step"] == i
                and all(t[k] == r[k] for k in ("candidate", "evidence", "content_sha256"))
                for i, (t, r) in enumerate(zip(gp_history, rows))
            ),
            "need forecasts for the verified prefix",
        )
        state = gp.fit(gp_history)
    objective = policy.get("objective", "pass_probability")
    require(objective in ("pass_probability", EFFICIENCY), "unknown acquisition objective")
    efficient = objective == EFFICIENCY
    remaining = policy["budget"] - len(rows) - (settlement or {}).get("interrupted_count", 0)
    require(remaining >= 0, "joint budget exceeded")
    seen = {r["candidate"] for r in rows}
    # A fallback consumes its trial, identity and cost, but it does not
    # describe the declared mix. Never condition the GP on its timing.
    training = [r for r in rows if not mix.missed(r)]
    if rows and mix.missed(rows[-1]):
        continuation_floor = None
    held = {k: v["memory"]["reasons"] for k, v in items.items() if v["memory"]["route"] == "avoid"}
    if rewrite_recall is not None:
        # Filter before affordability, cold start and both GP lookahead steps.
        # Fixed batches never contribute service training labels or new charges.
        for key, reasons in rewrite_recall["held"].items():
            held[key] = [*held.get(key, []), *reasons]
    options = [v for k, v in items.items() if k not in seen and k not in held]
    price = case.get("price")
    quantile = risk.validate(policy[risk.KEY]) if risk.KEY in policy else None
    regime = risk.regime_enabled(policy)
    require(quantile is None or settlement is not None, "cost risk needs settled screen leases")
    if efficient:
        require(
            isinstance(price, dict)
            and positive(price.get("card_seconds"))
            and all(positive(item.get("card_seconds")) for item in items.values()),
            "efficiency needs a price and positive card-seconds",
        )
    reserved = "rewrite_reserves_sha256" in case
    require(not reserved or price is not None, "rewrite validation requires a screen budget")
    budget = None
    accounting = {}
    if rows and "arrival_tail" in rows[-1]:
        from switch_arrival_tail import followup

        review = followup(rows[-1]["arrival_tail"], rows[-1]["arrival_witness"])
        if review:
            accounting["arrival_followup"] = review
    if rewrite_recall is not None:
        accounting["rewrite_recall"] = rewrite_recall
    update = rows[-1].get("profile_update") if rows else None
    if update:
        accounting["profile_update"] = update
    seconds = None
    if price is not None:
        budget = switch_screen_budget.Budget(
            case, items, rows, settlement=settlement, quantile_bp=quantile, regime=regime
        )
        affordable = budget.fits
        seconds = max(0, budget.left) / switch_screen_budget.NS
        accounting["screen_budget"] = budget.summary()
        if reserved:
            for item in options:
                if "rewrite_reserve" not in item:
                    held[item["candidate"]] = ["missing fixed-batch reservation"]
            options = [item for item in options if "rewrite_reserve" in item]
        feasible = [v for v in options if affordable(v)]
        if quantile is not None:
            # Keep the fixed-price exclusions visible even if no trial remains.
            blocked = [v for v in options if not affordable(v)]
            accounting["screen_cost_risk"] = dict(
                quantile_bp=quantile,
                excluded=len(blocked),
                newly_excluded=sum(
                    budget.forecasts[v["candidate"]]["quoted_ns"] + budget.terminal(v)
                    <= budget.left
                    for v in blocked
                ),
                minimum_deficit_ns=min(
                    (budget.completion(v) - budget.left for v in blocked), default=None
                ),
            )
        if options and not feasible:
            remaining = 0
        options = feasible
    common = dict(
        remaining=remaining,
        estimated_card_seconds_left=seconds,
        held=held,
        **accounting,
        deployment_permitted=False,
        device_requested=False,
    )
    if _context is not None:
        _context.update(budget=budget, settlement=settlement)
    if efficient:
        common["objective"] = objective
    if adaptive:
        common["adaptive_gp"] = True
    if full:
        common["full_lookahead"] = True
    if state is not None:
        common["gp_calibration"] = state
    if any(r["hard_failures"] for r in rows):
        return dict(**common, action="quality_review")
    if (settlement or {}).get("reprofile_review"):
        return dict(
            common, action="reprofile_review", remaining=0, reason="unreviewed_reprofile_failure"
        )
    if budget is not None and budget.left < 0:
        return dict(common, action="budget_review", remaining=0)
    if update and update["inconclusive"]:
        # A paid, fully released observation can be inconclusive. Preserve
        # it for audit without treating tail data as a consensus or a pass.
        return dict(common, action="profile_review", reason="inconclusive_reprofile")
    if reserved and rows and rows[-1].get("screening_pass") is True:
        winner = items[rows[-1]["candidate"]]
        reserve = winner["rewrite_reserve"]
        common["rewrite_validation"] = dict(
            reserve,
            candidate=winner["candidate"],
            available_ns=budget.left,
            deficit_ns=max(0, reserve["total_ns"] - budget.left),
        )
        return dict(
            common,
            action="screening_pass" if budget.terminal(winner) <= budget.left else "budget_review",
            remaining=policy["budget"] - len(rows) - (settlement or {}).get("interrupted_count", 0),
        )
    # The verifier combines relative and (when supplied) absolute goals across
    # workloads. A screen can pass during cold start, before fitting the GP.
    if efficient and any(r.get("screening_pass") is True for r in rows):
        return dict(common, action="screening_pass", remaining=policy["budget"] - len(rows))
    if profile["dominant"] == "unknown":
        return dict(**common, action="profile_review")
    if not remaining or not options:
        return dict(**common, action="budget_review" if not remaining else "no_candidate")

    def cold(item):
        m = item["memory"]
        bound = (
            m["net_lower"]
            if m["route"] == "probe"
            else (item["transfer"] or {}).get("net_lower", 0)
        )
        hint = feedback.direction(update, item["settings"])
        return (
            bound > 0,
            bound,
            item["heuristic"] + hint,
            -item["primary_mechanisms"],
            item["candidate"],
        )

    if profile.get("source") == "rewrite_msprof" and len(rows) < 2:
        # A tie between unrelated changes is not evidence that any of them
        # addresses this profile. Preserve a positive reviewed prior.
        from switch_rewrite_diagnosis import AXES

        family = profile["dominant"]
        axes = [
            k for k in AXES[family] if k != "prefill_chunk" or case.get("chunked_prefill", True)
        ]
        if family in ("queue", "sync"):
            return dict(
                **common,
                action="profile_review",
                review_axes=axes,
                reason="check_arrivals_or_synchronization",
            )
        mechanism = {
            "communication": "less_collective_work",
            "compute": "compute_path",
            "memory": "memory_pressure",
            "launch": "launch",
            "compile": "compile",
            "schedule": "schedule",
            "capacity": "capacity",
        }[family]
        for item in options:
            if (family == "capacity" or not cold(item)[0]) and item["hints"][mechanism] <= 0:
                held[item["candidate"]] = ["no positive " + family + " hypothesis"]
        options = [item for item in options if item["candidate"] not in held]
        if not options:
            return dict(
                **common,
                action="profile_review",
                review_axes=axes,
                reason="no_directional_candidate",
            )
    options.sort(key=cold, reverse=True)
    # Bound the O(k^2) lookahead. Include diverse layouts even with many local variants.
    shortlist = []
    layouts = set()
    for item in options:
        layout = tuple(item["settings"][k] for k in ("tp", "dp", "pp"))
        if layout not in layouts and len(shortlist) < 6:
            layouts.add(layout)
            shortlist.append(item)
    shortlist = shortlist + [x for x in options if x not in shortlist]
    ordered = shortlist
    shortlist = budget.shortlist(ordered, remaining, efficient) if budget else ordered[:12]
    shortlist.sort(key=cold, reverse=True)
    method = "profile_seed"
    if (
        (efficient or reserved)
        and len(training) < 2
        and remaining >= 2
        and not cold(shortlist[0])[0]
    ):
        # With no positive prior or fitted model a profile hint is not a
        # probability. Preserve the option of a second draw after a miss.
        # The two cheapest trials survived truncation whenever a pair fits.
        def permits_next(first):
            return any(other is not first and affordable(first, other) for other in shortlist)

        if not permits_next(shortlist[0]):
            seed = next((item for item in shortlist[1:] if permits_next(item)), None)
            if seed is not None:
                common["seed_constraint"] = "preserve_affordable_successor"
                shortlist = [seed] + [item for item in shortlist if item is not seed]
    if len(training) >= 2:
        # Use the same solver for the diverse pool, marginal batches and
        # promoted pool. The audit can change diagnostics but not this choice.
        if adaptive:
            from switch_adaptive_gp import search as forecast
        else:
            forecast = search

        def features(cfg):
            return encode(case, cfg, profile) + feedback.interactions(
                update, cfg, chunked=case.get("chunked_prefill", True)
            )

        x = [features(items[r["candidate"]]["settings"]) for r in training]
        y = [r["margins"] for r in training]
        if _forecasts is not None:
            scope = digest(
                [
                    case,
                    profile,
                    policy,
                    [(r["candidate"], r.get("evidence"), r.get("content_sha256")) for r in rows],
                ]
            )

        def edges(batch):
            return [
                [
                    remaining >= 2 and i != j and (not budget or affordable(a, b))
                    for j, b in enumerate(batch)
                ]
                for i, a in enumerate(batch)
            ]

        def predict(batch, mask):
            q = [features(i["settings"]) for i in batch]
            costs = (
                [budget.screen(v) / switch_screen_budget.NS for v in batch] if efficient else None
            )
            terminal = (
                [budget.terminal(v) / switch_screen_budget.NS for v in batch]
                if efficient and reserved
                else None
            )
            params = dict(
                successors=mask,
                card_seconds=costs,
                **(_numerics or {}),
                **({"condition_last": True} if conditional else {}),
                **({"pass_costs": terminal} if terminal is not None else {}),
                **({"calibration": state} if state is not None else {}),
            )
            if _forecasts is None:
                ranked = forecast(x, y, q, **params)
            else:
                ranked = _forecasts._score(forecast, scope, batch, budget, x, y, q, params)
            enriched = []
            for prediction in ranked:
                if not enabled and state is not None:
                    # Shadow replay must choose and price the original, uncorrected policy.
                    raw = prediction["raw_gp"]
                    prediction = dict(raw, raw_gp=raw, shadow_gp=prediction)
                row = dict(batch[prediction["index"]], predicted_margins=prediction["margins"])
                row.update({k: v for k, v in prediction.items() if k not in ("index", "margins")})
                if efficient:
                    row["expected_total_card_seconds"] = math.fsum(
                        [budget.paid / switch_screen_budget.NS, row["expected_card_seconds"]]
                    )
                enriched.append(row)
            return enriched

        if full:
            # At most 128 enumerated layouts and one admitted operator. Filter
            # prior vetoes, dated holds and hard budgets before building edges.
            require(len(options) <= 129, "too many joint candidates for full lookahead")
            full_mask = edges(options)
            common["lookahead_graph"] = _graph(options, full_mask, budget)
            if common["lookahead_graph"]["directed_edges"]:
                # The conditional maximum is taken inside the expectation.
                # Splitting successors by batch would lose adaptive policies.
                shortlist = options
                common["marginal_candidates"] = len(options)
                successors = full_mask
            else:
                # Independent marginals can still be scored in bounded blocks.
                successors = edges(shortlist)
        else:
            successors = edges(shortlist)
        method = "two" if any(map(any, successors)) else "one"
        conditional = adaptive and efficient and continuation_floor is not None and method == "one"
        if conditional:
            # Use the same task and calibration fit as the two-step quote.
            # The last observation conditions that fit; eligibility and cost
            # still come from the current verified budget and screen prefix.
            common["conditional_on_step"] = len(rows) - 1
            if gp_history is not None:
                state = gp.fit(gp_history[:-1])
                common["gp_calibration"] = state
        shortlist = predict(shortlist, successors)

        def rate(item):
            return (item[EFFICIENCY], item["pass_probability"], cold(item))

        def chance(item):
            # Prefer the better first draw, then lower spend, only on exact ties.
            return (
                item[method],
                item["one"],
                -budget.completion(item) if budget else 0,
                cold(item),
            )

        if len(options) > len(shortlist):
            # The quadratic budget limits conditional pairs, not first-draw
            # marginals. Share the same draws and calibration across batches.
            inside = {item["candidate"] for item in shortlist}
            other = [v for v in options if v["candidate"] not in inside]
            singles = []
            for start in range(0, len(other), 12):
                batch = other[start : start + 12]
                singles.extend(predict(batch, [[False] * len(batch) for _ in batch]))
            common["marginal_candidates"] = len(options)
            if method == "one":
                shortlist.extend(singles)
            elif efficient:
                # A feasible single trial is always a lower bound on the best
                # policy. Promote the omitted winner and recheck all edges.
                best = max(singles, key=rate)
                if best[EFFICIENCY] > max(v[EFFICIENCY] for v in shortlist):
                    anchor = items[best["candidate"]]
                    promoted = [anchor] + [v for v in ordered if v is not anchor]
                    batch = budget.shortlist(promoted, remaining, True)
                    batch.sort(key=cold, reverse=True)
                    shortlist = predict(batch, edges(batch))
                    common["promoted_single"] = best["candidate"]
            else:
                # The strongest omitted marginal can improve a pair even if it
                # cannot beat that pair alone. Compare one bounded alternative
                # to the diverse pool, keeping the better executable policy.
                leaders = sorted([*shortlist, *singles], key=lambda v: chance(v)[1:], reverse=True)
                ordered_gp = [items[v["candidate"]] for v in leaders]
                batch = (
                    budget.shortlist(ordered_gp, remaining, False) if budget else ordered_gp[:12]
                )
                promoted_ids = [v["candidate"] for v in batch if v["candidate"] not in inside]
                if promoted_ids:
                    batch.sort(key=cold, reverse=True)
                    challenger = predict(batch, edges(batch))
                    if max(map(chance, challenger)) > max(map(chance, shortlist)):
                        shortlist = challenger
                        common["promoted_marginals"] = promoted_ids
        if efficient:
            # At the last real continuation use updated observations in the
            # same conditional decision as the simulated second draw. With
            # further budget, reoptimize the rolling two-step rate.
            if continuation_floor is not None and method == "one":
                common["continuation_floor"] = continuation_floor
                for row in shortlist:
                    row["continuation_value"] = continuation_value(
                        row["pass_probability"], continuation_floor, row["expected_card_seconds"]
                    )
                shortlist.sort(
                    key=lambda i: (i["continuation_value"], i[EFFICIENCY], cold(i)), reverse=True
                )
                shortlist = shortlist[:12]
                if shortlist[0]["continuation_value"] <= 0:
                    return dict(
                        **common, action="efficiency_stop", method=method, ranking=shortlist
                    )
            else:
                shortlist = sorted(shortlist, key=rate, reverse=True)
        else:
            shortlist = sorted(shortlist, key=chance, reverse=True)
    if _guidance is not None:
        from switch_arrival_guidance import prioritize

        metric = None if method == "profile_seed" else EFFICIENCY if efficient else method
        if "continuation_floor" in common:
            metric = "continuation_value"
        shortlist, common["arrival_guidance"] = prioritize(
            shortlist,
            items[rows[-1]["candidate"]]["settings"],
            _guidance,
            method,
            metric,
            remaining,
            budget,
            cold,
        )
    shortlist = shortlist[:12]
    if quantile is not None:
        shortlist = [
            dict(v, screen_cost_forecast=budget.forecasts[v["candidate"]]) for v in shortlist
        ]
    chosen = shortlist[0]
    if reserved:
        common["rewrite_validation"] = dict(
            chosen["rewrite_reserve"],
            candidate=chosen["candidate"],
            available_ns=budget.left - budget.screen(chosen),
            deficit_ns=0,
        )
    request = dict(
        step=len(rows),
        **({"hypic_replay_sha256": digest(case["hypic_replay"])} if "hypic_replay" in case else {}),
        **({"chunked_prefill": case["chunked_prefill"]} if "chunked_prefill" in case else {}),
        policy_sha256=digest(policy),
        case_sha256=digest(case),
        previous=[dict(identity=r["evidence"], content=r["content_sha256"]) for r in rows],
        candidate=chosen["candidate"],
        control=case["baseline"],
        treatment=chosen["settings"],
        primary_mechanisms=chosen["primary_mechanisms"],
        attribution="joint-only" if chosen["primary_mechanisms"] > 1 else "single-mechanism",
        deployment_permitted=False,
        device_requested=False,
    )
    # Pin the prior before collecting the target measurement. A later adoption
    # cannot retroactively enter calibration just because the top layout stayed put.
    if chosen["transfer"] or chosen["memory"]["evidence"]:
        request["prior_sha256"] = digest(chosen["transfer"] or chosen["memory"])
    if "transfer_review" in chosen:
        # A reviewed exclusion is a dependency, never a numerical prior.
        request["transfer_review_sha256"] = digest(chosen["transfer_review"])
    if enabled and "raw_gp" in chosen:
        request["gp_forecast_sha256"] = gp.commitment(state, chosen)
    if "lookahead_graph" in common:
        request["lookahead_graph_sha256"] = common["lookahead_graph"]["graph_sha256"]
    if update:
        request["profile_update_sha256"] = digest(update)
    if _guidance is not None:
        from switch_arrival_guidance import PIN

        request[PIN] = digest(common["arrival_guidance"])
    if reserved:
        request["rewrite_reserve_sha256"] = digest(common["rewrite_validation"])
        if rewrite_recall is not None:
            request["rewrite_history_sha256"] = case["rewrite_reserves_sha256"]
        if quantile is not None:
            request[risk.PIN] = digest(chosen["screen_cost_forecast"])
        if settlement is not None:
            request[prefix.PREFIX] = settlement["prefix_sha256"]
        if separation.PIN in case:
            request[separation.PIN] = case[separation.PIN]
    return dict(**common, action="screen", method=method, request=request, ranking=shortlist)


def plan(
    case,
    space,
    profile,
    policy,
    receipts=(),
    *,
    root=ROOT,
    before=None,
    calibration_audit=False,
    aux_trace=None,
    rewrite_reserves=None,
    screen_allocation=None,
    screen_allocation_sha256=None,
    screen_diagnostic=None,
    screen_model=None,
    arrival_guidance=None,
    screen_cost_audit_bp=None,
    _cost_audit=None,
    _review_audit=None,
    _review_floors=None,
    _decision_audit=None,
    _blocked=None,
    _forecasts=None,
):
    """Reconstruct every prefix and reject selection, workload and proof drift."""
    if _forecasts is None:
        _forecasts = ForecastReplay()
    require(len(receipts) <= policy["budget"], "joint budget exceeded")
    focus = None
    sources = {}
    if arrival_guidance is not None:
        import switch_arrival_guidance as guidance

        sources = guidance.entries(arrival_guidance, len(receipts), case, policy)
    enabled = policy.get("gp_calibration", False)
    require(
        type(enabled) is bool and type(calibration_audit) is bool, "invalid GP calibration flag"
    )
    history = [] if enabled or calibration_audit else None
    audit, consumed = aux.verify(case, aux_trace, policy=policy, before=before)
    if audit:
        import switch_space

        require(
            digest(space) == digest(switch_space.enumerate_space(case)),
            "auxiliary search space drift",
        )
    items = prepare(case, space, profile, policy, root=root, before=before)
    recall = None
    previous_runs = None
    floors = {}
    if "rewrite_reserves_sha256" in case or rewrite_reserves is not None:
        from switch_rewrite_budget import attach, control_pin

        recall = attach(case, policy, items, rewrite_reserves, before=before)
        if recall is not None:
            from switch_rewrite_history import PriorExecutions

            from switch_rewrite_cutoff import releases, require_visible

            require_visible(rewrite_reserves["reviews"], before=before)
            floors = releases(rewrite_reserves["reviews"])
            previous_runs = PriorExecutions(rewrite_reserves)
        if profile.get("source") == "rewrite_msprof":
            require(
                control_pin(rewrite_reserves["entries"][0]["plan"]) == profile["control_sha256"],
                "different reserved rewrite control",
            )
    if profile.get("source") == "rewrite_msprof" or separation.PIN in case:
        require(
            profile.get("source") == "rewrite_msprof"
            and separation.PIN in case
            and case[separation.PIN] == profile["evidence_sha256"],
            "different rewrite profile for screening",
        )
    shadow = None
    if _review_audit is not None:
        from switch_rewrite_shadow import Shadow

        require(
            type(_review_audit) is dict
            and not _review_audit
            and rewrite_reserves is not None
            and before is not None
            and policy["scope"] == "offline",
            "review audit requires dated offline planning with fixed-batch reserves",
        )
        shadow = Shadow(recall, before, calibration=history is not None)
    funding = prefix.start(
        case,
        rewrite_reserves,
        receipts,
        screen_allocation,
        screen_allocation_sha256,
        screen_diagnostic,
        screen_model,
    )
    if funding is not None:
        clock = funding.header["clock_sha256"]
        funding.after = max(funding.after, floors.get(clock, 0))
    if _review_floors is not None:
        require(shadow is not None and not _review_floors, "need a fresh review clock index")
        _review_floors.update(floors)
    active_bp = risk.validate(policy[risk.KEY]) if risk.KEY in policy else None
    regime = risk.regime_enabled(policy)
    audit_bp = active_bp if screen_cost_audit_bp is None else risk.validate(screen_cost_audit_bp)
    if audit_bp is not None:
        require(
            funding is not None and (active_bp is None or active_bp == audit_bp),
            "cost audit needs settled screen leases and matching policy quantile",
        )
    require(screen_cost_audit_bp is None or _cost_audit is not None, "missing cost audit output")
    scores = []
    previous_ids = switch_rebase.proof_ids(policy)
    seen = previous_ids.copy()
    require(
        funding is None or funding.claimed.isdisjoint(seen), "reused screening allocation proof"
    )
    separation.check_screen(profile, seen)
    past = spec.evidence_ids(case) | consumed
    require(past.isdisjoint(previous_ids), "draft evidence included in earlier trials")
    for item in items.values():
        for sample in item["memory"]["evidence"]:
            past.update(switch_memory._identities(sample))
        if item["transfer"]:
            past.update(item["transfer"]["evidence"])
            past.update(item["transfer"].get("canonical_evidence", ()))
        review = item["transfer"] or item.get("transfer_review", {})
        for field in ("held_sources", "remaining"):
            for record in review.get(field, ()):
                past.update(switch_memory._identities(record))
    rows = []
    requests = []
    floor = None
    context = {} if _decision_audit is not None else None

    def choose(*, final=False):
        def draw(settlement):
            if previous_runs is not None:
                previous_runs.check(
                    seen | (funding.claimed if funding is not None else set()),
                    fingerprints=profile.get("execution_fingerprints", ()),
                )
            actual = select(
                case,
                items,
                profile,
                policy,
                rows,
                continuation_floor=floor,
                gp_history=history if enabled or not final else None,
                settlement=settlement,
                rewrite_recall=recall,
                _context=context if final else None,
                _forecasts=_forecasts,
                _guidance=focus,
            )
            if shadow is not None:
                # Only the shared prefix precedes a paired follow-up. Later
                # actions on the observed path must not shift this boundary.
                if _review_floors is not None and funding is not None and not shadow.diverged:
                    _review_floors[clock] = funding.after
                shadow.capture(
                    actual,
                    lambda: select(
                        case,
                        items,
                        profile,
                        policy,
                        rows,
                        continuation_floor=shadow.floor,
                        gp_history=shadow.history if enabled or not final else None,
                        settlement=settlement,
                        rewrite_recall=None,
                        _forecasts=_forecasts,
                    ),
                )
            return actual

        return draw(None) if funding is None else funding.select(draw, seen)

    for receipt in receipts:
        step = choose()
        require(step["action"] == "screen", "no further trial permitted")
        # Reconstruct the rate threshold from the verified prefix. No field in
        # a submitted receipt can override the continuation or stopping rule.
        floor = step["ranking"][0].get(EFFICIENCY) if step["method"] == "two" else None
        req = step["request"]
        if audit_bp is not None and _cost_audit is not None:
            forecast = risk.Forecasts(
                audit_bp, items, rows, step["screen_budget"]["settlement"]
            ).shadow(items[req["candidate"]], regime=regime)
        row = evidence.verify(case, policy, req, receipt, seen)
        # A capture expires after one choice. Its identities stay consumed even
        # though none of its instrumented clocks enter the observation history.
        focus = None
        if len(rows) in sources:
            focus = guidance.verify(case, policy, req, receipt, row, seen, past, sources[len(rows)])
        separation.check_screen(profile, seen)
        if case.get("price") is not None:
            row["screen_usage"] = switch_screen_usage.assess(
                case, req, receipt, items[row["candidate"]]
            )
        if funding is not None:
            funding.close(req, row, receipt, seen)
            if audit_bp is not None and _cost_audit is not None:
                state = funding.snapshot()
                loss = state.get("reprofile_failed_ns", [0])[-1]
                scores.append(
                    risk.compare(step, forecast, state["charged_ns"][-1] - loss, failure_ns=loss)
                )
        feedback.verify_update(case, policy, profile, req, receipt, row, funded=funding is not None)
        require(past.isdisjoint(seen - previous_ids), "already included in prior")
        require(
            past.isdisjoint((row["evidence"], row["content_sha256"])), "already included in prior"
        )
        if history is not None:
            history.append(gp.observe(step, row))
        if shadow is not None:
            shadow.advance(row)
        item = items[row["candidate"]]
        prior = item["memory"]
        link = item["transfer"]
        if link:
            require(not prior["evidence"], "ambiguous exact and transfer prior")
            prior = dict(
                posterior=link["posterior"],
                sd=link["sd"],
                route="probe",
                evidence=[dict(id=k) for k in link["ids"]],
            )
        fit = calibrate(row, prior, policy["noise"], policy["cost"], receipt=receipt)
        if link:
            fit.update(
                prior_kind="cross_model", prior_sd=link["sd"], prior_evidence=link["evidence"]
            )
        row["calibration"] = fit
        rows.append(row)
        requests.append(req)
    eligible = [r for r in rows if r["screening_pass"]]
    # Keep GP labels, screen stops and the formal benchmark reserve tied to
    # performance. Only rank transferable options by the calibrated net bound.
    reviewed = [r for r in eligible if switch_rebase.reviewable(r)]
    decision = choose(final=True)
    if _decision_audit is not None:
        import switch_decision_audit

        def replay_design(params, *, bounded=False):
            # Use only the final verified prefix. No shadow trial can advance
            # a lease, residual history or the frozen continuation threshold.
            return select(
                case,
                items,
                profile,
                dict(policy, full_lookahead=False) if bounded else policy,
                rows,
                continuation_floor=floor,
                gp_history=history if enabled else None,
                settlement=context["settlement"],
                rewrite_recall=recall,
                _numerics=params,
                _forecasts=_forecasts,
                _guidance=focus,
            )

        _decision_audit.update(
            switch_decision_audit.audit(
                decision,
                replay_design,
                context["budget"],
                adaptive=evidence.adaptive_enabled(policy),
            ),
            case_sha256=digest(case),
            policy_sha256=digest(policy),
            profile_sha256=digest(profile),
            observations_sha256=digest(rows),
        )
    if shadow is not None:
        _review_audit.update(
            shadow.summary(),
            case_sha256=digest(case),
            policy_sha256=digest(policy),
            profile_sha256=digest(profile),
            reserves_sha256=digest(rewrite_reserves),
        )
    if funding is not None and _blocked is not None:
        _blocked.update(funding.claimed)
    if audit_bp is not None and _cost_audit is not None:
        _cost_audit.update(
            risk.report(scores, audit_bp, enabled=active_bp is not None, regime=regime)
        )
    return dict(
        decision=decision,
        **({"gp_calibration": gp.report(history, enabled=enabled)} if history is not None else {}),
        **({"auxiliary_audit": audit} if audit else {}),
        observations=rows,
        **({"verified_ids": sorted(seen - previous_ids)} if rows else {}),
        **(
            {"screen_proofs": [separation.identities(r) for r in receipts]}
            if rows and rewrite_reserves is not None
            else {}
        ),
        **({separation.PIN: case[separation.PIN]} if separation.PIN in case else {}),
        requests=requests,
        best_screened=max(eligible, key=lambda r: r["gain"])["candidate"] if eligible else None,
        best_review_candidate=(
            max(reviewed, key=lambda r: r["calibration"]["net_lower"])["candidate"]
            if reviewed
            else None
        ),
        scope=policy["scope"],
        deployment_permitted=False,
        device_requested=False,
    )

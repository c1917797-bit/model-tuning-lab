"""Independent, closed-loop query_rewrite timings. No endpoints are accepted by the CLI."""

import argparse
from collections import defaultdict
from pathlib import Path
import json

import switch_concurrent_metrics as metrics
import switch_concurrent_capture as collector
import switch_concurrent_client as client
import switch_concurrent_frontend as frontend
import switch_concurrent_source as sources
import switch_query_rewrite as fixed
import switch_rewrite_engine as engine
import switch_rewrite_preflight as prep
from switch_rewrite_dataset import ROWS, SHA256, WIDTHS, corpus, check_token_bindings
from switch_rewrite_metrics import CONTROL, CANDIDATE, INCUMBENT, sample_id
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

SCHEMA = "switch-concurrent/v4"
PURPOSE = "rewrite_concurrent"
S = 1_000_000_000


def schedule(repeats):
    # Two distinct paired studies. Never borrow an optimized round across controls.
    for control in (CONTROL, INCUMBENT):
        for width in WIDTHS:
            for index in range(repeats):
                pair = (control, CANDIDATE)
                for name in pair if index % 2 == 0 else reversed(pair):
                    yield dict(control=control, concurrency=width, repeat=index, arm=name)


def inspect(*, repeats=3, warmups=1):
    keys = list(corpus())
    jobs = list(schedule(repeats))
    return dict(
        schema=SCHEMA,
        dataset_sha256=SHA256,
        order_sha256=digest(keys),
        arrival_mode="closed_loop",
        endpoint="/v1/completions",
        raw_chatml=True,
        prefix_cache=False,
        profiling=False,
        retries=0,
        widths=list(WIDTHS),
        rows=len(keys),
        padding=0,
        repeats=repeats,
        warmups=warmups,
        sessions=len(jobs),
        measured_requests=len(jobs) * ROWS,
        warmup_requests=sum(job["concurrency"] for job in jobs) * warmups,
        schedule_sha256=digest(jobs),
        device_requested=False,
        timing_measured=False,
    )


def _settings(plan):
    profile = plan.get("preflight", {}).get("profiles", {}).get("new", {})
    if "concurrent_validation" not in profile:
        return None
    settings = profile["concurrent_validation"]
    required = {"aliases", "session_s", "cleanup_s", "timeout_s"}
    require(
        type(settings) is dict
        and required
        <= settings.keys()
        <= required | {"source", "patch_sha256", "stop_ids", "supervisor"},
        "invalid concurrent validation settings",
    )
    if "supervisor" in settings:
        from switch_concurrent_plan import check_supervisor

        check_supervisor(settings, plan["preflight"]["profiles"]["configs"].values())
    frozen = dict(
        {"source": None, "patch_sha256": None, "stop_ids": None, "supervisor": None}, **settings
    )
    aliases = frozen["aliases"]
    if type(aliases) is dict and type(aliases.get(CANDIDATE)) is dict:
        from switch_concurrent_plan import resolve

        _, config = prep._layout(plan["preflight"]["profiles"], CANDIDATE)
        frozen["aliases"] = resolve(aliases, config["max_model_len"])
    return frozen


def _stops(plan, supplied):
    """Reconcile both fixed arms with tokenizer evidence before pricing the service."""
    if plan["scope"] == "fixture":
        require(supplied is None, "test inputs cannot approve serving stop IDs")
        return None
    require(
        supplied is None or type(supplied) is dict and supplied.keys() == {"new", "old"},
        "need the two generation stop lists",
    )
    stops = {}
    for name, role in prep.ROLES.items():
        tok = plan["preflight"]["tokens"][role]
        spec = plan["arms"][name]
        contract = tok.get("stop_contract")
        require(
            digest(contract) == digest(spec.get("stop_contract"))
            and (contract is None or type(contract) is dict and "stop_ids" in contract),
            "different fixed and service tokenizer contracts",
        )
        generation = tok.get("generation_stops") if contract is None else contract
        pin = plan["preflight"]["manifests"][prep.SIDES[role]]["tokenizer_files"].get(
            "generation_config.json"
        )
        require(
            bound_sha(pin)
            and type(generation) is dict
            and generation.get("generation_config_sha256") == pin
            and type(generation.get("stop_ids")) is list
            and (contract is None or "generation_stops" not in tok),
            "missing or changed generation configuration",
        )
        ids = generation["stop_ids"]
        selected = supplied[role] if supplied is not None else ids
        require(
            type(selected) is list and digest(selected) == digest(ids),
            "missing or changed generation stop IDs",
        )
        checked = list(client._stops(selected))
        require(
            all(i < tok["vocab_size"] for i in checked)
            and stops.setdefault(role, checked) == checked,
            "unknown or inconsistent serving stop IDs",
        )
    return stops


def _arm_stops(rule, name):
    return None if rule["scope"] == "cpu_test" else rule["stop_ids"][prep.ROLES[name]]


def commitment(plan):
    """Reserve each independently leased service session once, including cleanup."""
    settings = _settings(plan)
    if settings is None:
        return {}
    approval = review(plan, **settings)
    cards = sum(plan["arms"][job["arm"]]["devices"] for job in schedule(plan["repeats"]))
    return dict(
        concurrent_review_sha256=digest(approval),
        concurrent_reserve_ns=cards * approval["session_s"] * S,
    )


def review(
    plan,
    aliases,
    *,
    session_s,
    cleanup_s,
    timeout_s,
    source=None,
    patch_sha256=None,
    stop_ids=None,
    supervisor=None,
):
    """Freeze a separate approval boundary. An alias pin is an observed /v1/models card."""
    fixed.check(plan)
    require(plan["scope"] in ("offline_engine", "fixture"), "not a service input")
    prep.check(plan, execution=True)
    embedded = _settings(plan)
    if embedded is not None:
        if stop_ids is None:
            stop_ids = embedded["stop_ids"]
        if supervisor is None:
            supervisor = embedded["supervisor"]
        supplied = dict(
            supervisor=supervisor,
            stop_ids=stop_ids,
            aliases=aliases,
            source=source,
            patch_sha256=patch_sha256,
            session_s=session_s,
            cleanup_s=cleanup_s,
            timeout_s=timeout_s,
        )
        require(digest(embedded) == digest(supplied), "changed reserved service protocol")
    else:
        require(supervisor is None, "supervisor must be reserved before pricing")
    if plan["scope"] == "offline_engine":
        sources.checked(source)
        require(patch_sha256 is None or bound_sha(patch_sha256), "unbound treatment")
    else:
        require(
            source is None and patch_sha256 is None, "test input cannot claim a production frontend"
        )
    prompts = corpus()
    for tokens in plan["preflight"]["tokens"].values():
        check_token_bindings(prompts, tokens["requests"])
    require(
        type(aliases) is dict
        and aliases.keys() == plan["arms"].keys()
        and all(map(bound_sha, aliases.values())),
        "three approved alias identities required",
    )
    require(
        all(type(t) is int and t > 0 for t in (session_s, cleanup_s, timeout_s))
        and timeout_s <= 3600
        and timeout_s + cleanup_s <= session_s <= 86400,
        "invalid serving time limits",
    )
    scripts = {
        name: script_id("switch_" + name + ".py")
        for name in (
            "rewrite_concurrent",
            "concurrent_client",
            "concurrent_capture",
            "concurrent_metrics",
            "concurrent_host",
            "concurrent_gate",
            "concurrent_link",
            "concurrent_dispatch",
            "concurrent_app",
            "concurrent_process",
            "concurrent_plan",
            "concurrent_workers",
            "ascend_host",
            "concurrent_source",
            "concurrent_observer",
            "concurrent_frontend",
            "concurrent_ranks",
            "ascend_probe_worker",
            "ascend_engine",
            "ascend_lease",
            "rewrite_engine",
            "rewrite_separation",
            "probe",
            "pair_risk",
            "tuning",
            "trial",
            "auto_workload",
        )
    }
    return dict(
        inspect(repeats=plan["repeats"], warmups=plan["warmups"]),
        scripts=scripts,
        plan_sha256=digest(plan),
        aliases=dict(aliases),
        stop_ids=_stops(plan, stop_ids),
        supervisor=supervisor,
        source=source,
        patch_sha256=patch_sha256,
        images_sha256=digest(fixed._load(fixed.ROOT / "configs/switch_ascend_images.json")),
        scope="cpu_test" if plan["scope"] == "fixture" else "ascend",
        session_s=session_s,
        cleanup_s=cleanup_s,
        timeout_s=timeout_s,
    )


class Matrix:
    """Fold original per-request observations under the independently settled leases."""

    def __init__(self, plan, approval):
        embedded = _settings(plan)
        expected = review(
            plan,
            approval["aliases"],
            source=approval["source"],
            patch_sha256=approval["patch_sha256"],
            stop_ids=approval["stop_ids"] if embedded is None else embedded["stop_ids"],
            **{k: approval[k] for k in ("session_s", "cleanup_s", "timeout_s")},
        )
        require(digest(approval) == digest(expected), "changed serving protocol")
        self.plan, self.approval = plan, expected
        self.jobs = list(schedule(plan["repeats"]))
        self.keys = list(corpus())  # JSON object iteration order is not a request schedule.
        self.seen = {digest(approval), digest(plan)}
        self.answers = {}
        self.groups = defaultdict(list)
        self.orders = defaultdict(dict)
        self.panels = []
        self.charges = []
        self.failure = None
        self.diagnostic = None
        self.last = 0

    def next_job(self):
        index = len(self.charges)
        return None if self.failure or index == len(self.jobs) else self.jobs[index].copy()

    def _rows(self, rows, keys, job):
        name = job["arm"]
        refs = self.plan["preflight"]["tokens"][prep.ROLES[name]]["requests"]
        stats = metrics.summarize(
            rows,
            concurrency=job["concurrency"],
            max_tokens=self.plan["max_tokens"],
            stop_ids=_arm_stops(self.approval, name),
        )
        require(len(rows) == len(keys), "incomplete online corpus")
        require(
            all(a["start_ns"] <= b["start_ns"] for a, b in zip(rows, rows[1:])),
            "changed request issue order",
        )
        for key, row in zip(keys, rows):
            ref = refs[key]
            require(
                row["request_sha256"] == key and all(row[k] == v for k, v in ref.items()),
                "changed physical request or effective input",
            )
            require(
                row["end_ns"] - row["start_ns"] < self.approval["timeout_s"] * S, "request timeout"
            )
            family = (name == INCUMBENT, row["prompt_sha256"])
            out = (row["answer_sha256"], row["tokens"])
            if self.answers.setdefault(family, out) != out:
                self.failure = "output_drift"
            if row["tokens"] == self.plan["max_tokens"]:
                self.failure = "output_at_limit"
        return stats

    def add(self, body, lease):
        try:
            self._add(body, lease)
        except Exception:
            self.failure = "invalid_record"
            raise

    def _add(self, body, lease):
        job = self.next_job()
        require(job and digest(body["job"]) == digest(job), "out of order or blocked service round")
        require(
            set(body)
            == set("job start release failure alias warmups rows deadline_ns".split())
            | ({"frontend"} if self.approval["scope"] == "ascend" else set())
            | ({"diagnostic"} if body.get("diagnostic") is not None else set()),
            "unexpected service record",
        )
        name, width, control = job["arm"], job["concurrency"], job["control"]
        arm = self.plan["arms"][name]
        sid = sample_id(digest(arm), "benchmark", lease["lease_sha256"])
        opened = body["start"]
        engine._launch(opened, arm, sid, self.plan["preflight"]["settings_sha256"][name], self.seen)
        peaks = engine._exit(opened, body["release"], self.seen)
        start, end = lease["start_ns"], lease["end_ns"]
        deadline = body["deadline_ns"]
        require(
            all(type(t) is int for t in (start, end, deadline))
            and self.last <= start < end
            and lease["devices"] == arm["devices"]
            and lease["hardware_sha256"] == arm["hardware_sha256"]
            and deadline == start + (self.approval["session_s"] - self.approval["cleanup_s"]) * S,
            "lease, device or time mismatch",
        )
        self.charges.append(dict(**job, card_ns=(end - start) * arm["devices"], peak_bytes=peaks))
        self.last = end
        if "diagnostic" in body:
            d = body["diagnostic"]
            require(
                type(d) is dict
                and d.keys() == {"phase", "reason", "request_sha256", "started", "completed"}
                and d["phase"] in ("warmup", "measurement")
                and d["reason"] == body["failure"]
                and d["reason"] in collector._REASONS | {"timeout", "capture"},
                "invalid failure diagnostic",
            )
            batch = self.keys[:width] if d["phase"] == "warmup" else self.keys
            require(
                type(d["started"]) is int
                and type(d["completed"]) is int
                and 0 <= d["completed"] <= d["started"] <= len(batch)
                and d["started"] - d["completed"] <= width
                and (
                    d["request_sha256"] is None
                    or d["completed"] < d["started"]
                    and d["request_sha256"] in batch[: d["started"]]
                ),
                "impossible first failure position",
            )
            self.diagnostic = d
        # finish() owns the final clock. Time can cross the cap after sealing the body.
        if end - start > self.approval["session_s"] * S:
            self.failure = "overrun"
            return
        if body["failure"] is not None:
            require(
                self.diagnostic or body["failure"] in ("timeout", "capture", "overrun"),
                "unknown service failure",
            )
            self.failure = body["failure"]
            return
        require(
            body["alias"] == self.approval["aliases"][name]
            and type(body["warmups"]) is list
            and len(body["warmups"]) == self.plan["warmups"],
            "changed alias, missing warmup or session overrun",
        )
        prior = start
        for rows in body["warmups"]:
            stats = self._rows(rows, self.keys[:width], job)
            require(prior <= stats["start_ns"], "overlapping warmups")
            prior = stats["end_ns"]
        stats = self._rows(body["rows"], self.keys, job)
        if self.approval["scope"] == "ascend":
            self.orders[job["repeat"]][name] = frontend.verify(
                body["frontend"],
                self.approval["source"],
                opened,
                [*body["warmups"], body["rows"]],
                self.seen,
                patch_sha256=self.approval["patch_sha256"] if name == CANDIDATE else None,
                stop_ids=_arm_stops(self.approval, name),
            )
        require(
            prior <= stats["start_ns"] and stats["end_ns"] < deadline and stats["end_ns"] <= end,
            "measurement outside live lease or mixed with warmup",
        )
        self.groups[name].append(stats)
        if sum(map(len, self.groups.values())) == 2 * self.plan["repeats"]:
            same = arm_token(self.plan, control) == arm_token(self.plan, CANDIDATE)
            result = metrics.compare(
                self.groups[control], self.groups[CANDIDATE], same_tokenizer=same
            )
            panel = dict(control=control, concurrency=width, comparison=result)
            if self.approval["scope"] == "ascend":
                panel["request_order"] = [
                    dict(
                        repeat=i,
                        **frontend.compare_orders(
                            self.orders[i][control], self.orders[i][CANDIDATE]
                        ),
                    )
                    for i in range(self.plan["repeats"])
                ]
                self.orders.clear()
            self.panels.append(panel)
            self.groups.clear()
            if width == WIDTHS[-1] and any(not p["comparison"]["passed"] for p in self.panels):
                self.failure = "comparison_failed"

    def report(self):
        return dict(
            schema=SCHEMA,
            scope=self.approval["scope"],
            review_sha256=digest(self.approval),
            sessions=len(self.charges),
            required_sessions=len(self.jobs),
            next_job=self.next_job(),
            failure=self.failure,
            diagnostic=self.diagnostic,
            comparisons=self.panels,
            charges=self.charges,
            settled_card_ns=sum(x["card_ns"] for x in self.charges),
            timing_measured=False,
            online_passed=False,
            fixed_batch_evidence=False,
            quality_evidence=False,
            deployment_permitted=False,
        )


def arm_token(plan, name):
    return plan["arms"][name]["tokenizer_sha256"]


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("inspect")
    reserve = sub.add_parser("reserve")
    reserve.add_argument("plan", type=Path)
    frozen = sub.add_parser("extract", help="verify the embedded service contract for this layout")
    frozen.add_argument("plan", type=Path)
    freeze = sub.add_parser("review")
    freeze.add_argument("plan", type=Path)
    freeze.add_argument("aliases", type=Path)
    freeze.add_argument("--patch-sha256", help="approved new_optimized runtime patch, if any")
    freeze.add_argument("--frontend", type=Path, help="independently checked frontend inventory")
    freeze.add_argument("--stop-ids", type=Path, help="old and new generation stop lists")
    for name in ("session", "cleanup", "timeout"):
        freeze.add_argument("--" + name + "-s", type=int, required=True)
    play = sub.add_parser("replay")
    for name in ("plan", "review", "grant", "root"):
        play.add_argument(name, type=Path)
    play.add_argument("--grant-sha256", required=True)
    play.add_argument("--head-sha256", required=True)
    args = cli.parse_args(argv)
    if args.action == "inspect":
        result = inspect()
    elif args.action == "reserve":
        result = commitment(fixed._load(args.plan))
        require(result, "no concurrent validation in plan")
    elif args.action == "extract":
        plan = fixed._load(args.plan)
        settings = _settings(plan)
        require(settings is not None, "no concurrent validation in plan")
        result = review(plan, **settings)
    elif args.action == "review":
        result = review(
            fixed._load(args.plan),
            fixed._load(args.aliases),
            source=fixed._load(args.frontend) if args.frontend else None,
            stop_ids=fixed._load(args.stop_ids) if args.stop_ids else None,
            patch_sha256=args.patch_sha256,
            session_s=args.session_s,
            cleanup_s=args.cleanup_s,
            timeout_s=args.timeout_s,
        )
    else:
        import switch_concurrent_host

        result = switch_concurrent_host.replay(
            fixed._load(args.plan),
            fixed._load(args.review),
            fixed._load(args.grant),
            args.grant_sha256,
            args.root,
            head_sha256=args.head_sha256,
        )
    print(json.dumps(result, allow_nan=False, indent=2))
    return 0

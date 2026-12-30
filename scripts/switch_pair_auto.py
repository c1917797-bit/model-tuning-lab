"""Run an autonomous old/new text comparison. No device or remote execution API."""

import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

import switch_auto_cpu as cpu
import switch_auto_onboard as onboard
import switch_auto_quality as quality
import switch_auto_tune as tune
import switch_auto_workload as workload
import switch_checkpoint as checkpoint
import switch_large_layout as layout
import switch_large_search as search
import switch_large_tokens as tokens
import switch_pair_intake as inventory
import switch_rewrite_dataset as dataset
from switch_trial import digest, require, script_id
import switch_weight_files as files


SCRIPTS = (
    "pair_auto auto_cpu auto_native auto_stream auto_quality auto_workload auto_tune "
    "auto_onboard pair_intake checkpoint weight_files trial planner large_layout "
    "large_search large_tokens rewrite_tokenizer rewrite_dataset hybrid_layout "
    "quality_pairs rewrite_quality"
).split()


def _prepare(roots):
    checkpoint_dirs = all(p.is_dir() for p in roots.values())
    require(
        checkpoint_dirs or all(p.is_file() for p in roots.values()),
        "two directories or two configs required",
    )
    inputs = roots
    if checkpoint_dirs and not any(
        p.suffix.lower()
        in (".safetensors", ".pt", ".bin", ".gguf", ".pth", ".partial", ".incomplete")
        for d in roots.values()
        for p in d.iterdir()
    ):
        inputs = {k: v / "config.json" for k, v in roots.items()}
    identities = {k: files._inventory(v) for k, v in inputs.items() if v.is_dir()}
    pair = inventory.intake(inputs["source"], inputs["target"])
    layouts = {k: layout.inspect(p) for k, p in roots.items()}
    prompts = dataset.corpus()
    audits = {}
    for side, manifest in pair.get("manifests", {}).items():
        require(
            manifest["architecture"] == "qwen3_5",
            "CPU hybrid runner requires qwen3_5, use switch_pair_run.py for other architectures",
        )
        audit = tokens.inspect(roots[side], prompts)
        require(
            all(audit[k] == manifest[k] for k in ("config_sha256", "tokenizer_bundle_sha256"))
            and identities[side] == files._inventory(roots[side]),
            "changed tokenizer or weights",
        )
        audits[side] = audit
    screen = search.search(
        None,
        pair["architectures"]["target"],
        layouts["target"],
        pair.get("manifests", {}).get("target"),
        audits.get("target"),
    )
    jobs = onboard.build(pair, layouts, screen)
    return pair, jobs, audits, screen, identities


def _context(jobs, backend, suite, threads, short, business, cap):
    packages = {}
    for name in ("torch", "transformers", "safetensors", "tokenizers", "numpy", "scipy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(
        schema="switch-auto-context/v1",
        job_sha256=digest(jobs),
        scripts={k: script_id("switch_" + k + ".py") for k in SCRIPTS},
        host_sha256=digest(
            [
                platform.system(),
                platform.release(),
                platform.machine(),
                platform.processor(),
                os.cpu_count(),
                platform.node(),
            ]
        ),
        packages=packages,
        backend=backend,
        threads=threads,
        dataset_sha256=dataset.SHA256,
        suite_sha256=digest(quality._manifest(suite)),
        short=short,
        business=business,
        max_tokens=cap,
    )


def _records(folder, context):
    folder.mkdir(parents=True, exist_ok=True)
    require(not folder.is_symlink(), "local history must be a plain directory")
    records = []
    for i, path in enumerate(sorted(folder.glob("*.json"))):
        require(not path.is_symlink() and path.name == f"{i:08d}.json", "unexpected record or gap")
        stored = json.loads(path.read_bytes(), object_pairs_hook=checkpoint._unique)
        row = stored["record"]
        require(
            digest(row) == stored["sha256"]
            and digest(row["context"]) == digest(context)
            and row["sequence"] == i
            and row["previous"] == (records[-1]["sha256"] if records else None)
            and row["deployment_permitted"] is False,
            "changed CPU experiment history",
        )
        require(row["session"] == _session(records), "different CPU session")
        if row.get("progress"):
            directory = folder / f"study-{row['session']:08d}"
            for arm, snapshot in row["progress"].items():
                require(arm in workload.ARMS, "different CPU progress arm")
                # Check that every retained prefix is present. A process killed
                # after publishing a group can leave newer valid entries.
                index = snapshot["last_index"]
                require(
                    type(index) is int
                    and index >= 0
                    and not directory.is_symlink()
                    and not (directory / arm).is_symlink(),
                    "invalid CPU progress directory",
                )
                _, pin = workload._read(directory / arm / f"{index:08d}.json")
                require(pin == snapshot["progress_sha256"], "changed CPU progress prefix")
        if row.get("quality"):
            require(
                digest(quality.compare(row["answers"])) == digest(row["quality"]), "quality drift"
            )
        if row.get("business"):
            require(
                digest(workload.compare(row["raw_business"])) == digest(row["business"]),
                "workload drift",
            )
        records.append(stored)
    return records


def _store(folder, row):
    result = dict(record=row, sha256=digest(row))
    path = folder / f"{row['sequence']:08d}.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False, ensure_ascii=False)
        f.write("\n")
    return result


@contextmanager
def _threads(threads):
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    import torch

    require(str(torch.__version__).endswith("+cpu"), "CPU-only torch build required")
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        with torch.device("cpu"):
            yield
    finally:
        torch.set_num_threads(original)


def _priors(history):
    for stored in history:
        row = stored["record"]
        if row["action"] not in ("retain_native", "cpu_candidate_only"):
            continue
        if row["context"]["business"] and not row.get("business", {}).get("consistent_speedup"):
            continue
        tuning = row.get("tuning", {})
        if row["action"] == tuning.get("action") and tuning.get("history_entry"):
            yield tuning["history_entry"]


def _business_settings(outcome, threads):
    # A rejected or budget-limited search selects the baseline. Still measure
    # the distinct last-logit arm in the explicitly requested fixed batches.
    native = dict(threads=threads, optimized=False)
    candidate = (
        outcome["selected"]
        if outcome["performance_pass"]
        else dict(threads=threads, optimized=True)
    )
    require(candidate != native, "duplicate fixed-batch configuration")
    return dict(old_native=native, new_native=native, new_optimized=candidate)


def _session(history):
    # A full fixed-batch pass may span many CLI invocations. The timing journal
    # belongs to that pass, not to the individual invocation or the next study.
    if history and history[-1]["record"]["action"] in ("business_partial", "business_blocked"):
        return history[-1]["record"]["session"]
    return len(history)


def _business_action(progress):
    if any(p["status"] == "blocked" for p in progress.values()):
        return "business_blocked"
    if any(p["status"] != "complete" for p in progress.values()):
        return "business_partial"
    return "complete"


def _execute(
    roots,
    pair,
    jobs,
    audits,
    identities,
    suite,
    row,
    history,
    notify,
    *,
    session_dir=None,
    max_groups=None,
    widths=None,
):
    import torch

    ctx = row["context"]
    backend, threads = ctx["backend"], ctx["threads"]
    answers, stops, raw, models = {}, {}, {}, {}
    row.update(answers=answers, stops=stops, models=models)
    if ctx["business"]:
        require(backend == "native", "full fixed batches require the native CPU backend")
    prior = list(_priors(history))

    @contextmanager
    def load(side):
        notify("loading_" + side)
        manifest = pair["manifests"][side]
        with cpu.open_model(
            roots[side],
            manifest,
            audits[side],
            backend,
            identities[side],
            low_peak=ctx.get("low_peak", False),
        ) as runner:
            counters = models.setdefault(side, runner.model.metadata.copy())
            try:
                yield runner
            finally:
                for key, n in (
                    ("generations", runner.generations),
                    ("prefill_calls", runner.prefills),
                    ("decode_calls", runner.decodes),
                ):
                    counters[key] = counters.get(key, 0) + n

    def fixed(runner, name, cfg):
        torch.set_num_threads(cfg["threads"])
        runner.optimized = cfg["optimized"]
        row.setdefault("business_settings", {})[name] = dict(
            cfg, weights_sha256=jobs["arms"][name]["model_sha256"]
        )
        notify("fixed_" + name)
        # Runner.generate preflights the actual padded width and output cap
        # inside each call. A failed width never stops other widths.
        binding = digest([ctx, name, row["business_settings"][name], runner.model.metadata])
        report = workload.resume(
            name,
            runner.generate,
            session_dir / name,
            binding_sha256=binding,
            max_tokens=ctx["max_tokens"],
            max_calls=max_groups,
            widths=widths,
        )
        result = report.pop("record")
        if result is not None:
            raw[name] = result
        index = max(int(p.stem) for p in (session_dir / name).glob("*.json"))
        row.setdefault("progress", {})[name] = dict(
            report, binding_sha256=binding, last_index=index
        )

    for side in ("source", "target"):
        manifest = pair["manifests"][side]
        with load(side) as runner:
            for name in quality.ARMS:
                arm = jobs["arms"][name]
                if arm["side"] != side:
                    continue
                require(arm["model_sha256"] == manifest["weights_sha256"], "different CPU arm")
                runner.optimized = arm["optimized"]
                notify("quality_" + name)
                answers[name], stops[name] = runner.acquire(name, suite)
            if side == "target":
                panel = row["quality"] = quality.compare(answers)
                prompt = suite[0]["prompt"]
                notify("profile_target")
                if not panel["passed"] or any(
                    v["requests"] != v["natural_stops"] for v in stops.values()
                ):
                    row["diagnosis"] = runner.measure(
                        dict(threads=threads, optimized=False), prompt
                    )
                    row["action"] = "quality_veto" if not panel["passed"] else "review_truncation"
                    return
                notify("tuning")
                row["fresh_forwards"] = 0

                def measure(cfg):
                    point = runner.measure(cfg, prompt)
                    row["fresh_forwards"] += 1
                    return point

                outcome = row["tuning"] = tune.optimize(
                    measure,
                    max_threads=threads,
                    short=ctx["short"],
                    context_sha256=digest(ctx),
                    history=prior,
                    large=ctx.get("large", False),
                    journal=session_dir / "forwards" if session_dir is not None else None,
                )
                row["action"] = outcome["action"]
                if row["action"] in ("answer_mismatch", "review_previous_failure"):
                    return
                # A changed thread count must also pass the full answer suite.
                cfg = outcome["selected"]
                torch.set_num_threads(cfg["threads"])
                if outcome["performance_pass"] and (
                    cfg["threads"] != threads or not cfg["optimized"]
                ):
                    runner.optimized = cfg["optimized"]
                    proof, stop = runner.acquire("new_optimized", suite)
                    row["confirmation"] = dict(answer=proof, stops=stop)
                    checked = quality.compare(dict(answers, new_optimized=proof))
                    if not checked["passed"] or stop["requests"] != stop["natural_stops"]:
                        row["action"] = "quality_veto"
                        return
                if ctx["business"]:
                    settings = _business_settings(outcome, threads)
                    for name in ("new_native", "new_optimized"):
                        fixed(runner, name, settings[name])

    if ctx["business"]:
        # Never collect the expensive baseline until all quality checks pass.
        torch.set_num_threads(threads)
        with load("source") as runner:
            fixed(runner, "old_native", settings["old_native"])
        status = _business_action(row["progress"])
        if status != "complete":
            row["action"] = status
            return
        row["raw_business"] = raw
        row["business"] = workload.compare(raw)
        if not row["business"]["consistent_speedup"]:
            row["action"] = "retain_native"


def run(
    source,
    target,
    out,
    *,
    backend="auto",
    threads=4,
    short=False,
    business=False,
    low_peak=False,
    max_groups=None,
    widths=None,
    max_tokens=512,
    labels=None,
    dataset_name="business",
    notify=lambda state: None,
):
    roots = dict(source=inventory._local(source), target=inventory._local(target))
    base = inventory._local(out)
    require(
        all(
            p.resolve() != base.resolve() and p.resolve() not in base.resolve().parents
            for p in roots.values()
        ),
        "keep history outside models",
    )
    require(
        type(threads) is int
        and 1 <= threads <= max(1, os.cpu_count() or 1)
        and type(short) is type(business) is type(low_peak) is bool
        and (max_groups is None or (business and type(max_groups) is int and max_groups > 0))
        and (
            widths is None
            or (
                business
                and type(widths) in (tuple, list)
                and widths
                and all(type(b) is int and b in dataset.WIDTHS for b in widths)
                and len(set(widths)) == len(widths)
            )
        )
        and type(max_tokens) is int
        and 1 <= max_tokens <= 2048,
        "invalid CPU budget",
    )
    suite = quality.suite(labels, dataset=dataset_name)
    notify("inventory")
    pair, jobs, audits, screen, identities = _prepare(roots)
    ready = jobs["status"] == "ready_for_local_diagnostic"
    chosen = cpu.choose(pair, backend) if ready else "none"
    context = _context(jobs, chosen, suite, threads, short, business, max_tokens)
    require(not low_peak or not ready or chosen == "native", "low-peak mode requires native CPU")
    context.update(
        low_peak=low_peak,
        large=bool(
            ready and threads >= 3 and pair["manifests"]["target"]["parameter_count"] >= 10**9
        ),
        runtime_threads={
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    )
    folder = base / digest(context)
    history = _records(folder, context)
    row = dict(
        schema="switch-auto-pair/v1",
        sequence=len(history),
        session=_session(history),
        context=context,
        previous=history[-1]["sha256"] if history else None,
        jobs=jobs,
        capacity=screen,
        action=jobs["status"],
        scope="cpu_diagnostic",
        tokenization={
            k: dict(
                rows=len(v["requests"]),
                tokens_sha256=digest(v),
                max_input=max(r["input_tokens"] for r in v["requests"].values()),
                stop_contract=v.get("stop_contract"),
            )
            for k, v in audits.items()
        },
        deployment_permitted=False,
        device_requested=False,
        service_training=False,
        quality_evidence=False,
        performance_evidence=False,
    )
    if not ready:
        return _store(folder, row)
    if history and history[-1]["record"]["action"] in (
        "quality_veto",
        "review_truncation",
        "answer_mismatch",
        "review_previous_failure",
    ):
        row["action"] = "review_previous_failure"
        return _store(folder, row)
    start = time.monotonic_ns()
    try:
        with _threads(threads):
            _execute(
                roots,
                pair,
                jobs,
                audits,
                identities,
                suite,
                row,
                history,
                notify,
                session_dir=folder / f"study-{row['session']:08d}",
                max_groups=max_groups,
                widths=widths,
            )
    except Exception as error:
        row.update(action="incomplete", error=type(error).__name__)
        _store(folder, row)
        raise
    row["elapsed_ns"] = time.monotonic_ns() - start
    return _store(folder, row)


def summary(stored):
    row = stored["record"]
    tuning = row.get("tuning", {})
    return dict(
        action=row["action"],
        receipt_sha256=stored["sha256"],
        context_sha256=digest(row["context"]),
        sequence=row["sequence"],
        backend=row["context"]["backend"],
        scope=row["scope"],
        tokenization=row["tokenization"],
        capacity_candidates=len(row["capacity"]["candidates"]),
        quality_scores=row.get("quality", {}).get("scores"),
        quality_reasons=row.get("quality", {}).get("reasons"),
        stops=row.get("stops"),
        selected=tuning.get("selected") if row["action"] == "cpu_candidate_only" else None,
        measured_forwards=tuning.get("forward_calls", 0),
        fresh_forwards=row.get("fresh_forwards", 0),
        low_peak=row["context"].get("low_peak", False),
        batch_progress={k: v["batches"] for k, v in row.get("progress", {}).items()},
        prior_observations=tuning.get("prior_observations", 0),
        business_measured=bool(row.get("business")),
        service_training=False,
        device_requested=False,
        deployment_permitted=False,
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument(
        "--out", type=Path, default=Path.home() / ".cache" / "model-tuning-lab" / "auto"
    )
    cli.add_argument("--backend", choices=("auto", "native", "stream"), default="auto")
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--short", action="store_true", help="paired CPU screen only, no winner")
    cli.add_argument(
        "--business-cpu",
        dest="business",
        action="store_true",
        help="expensive 357-row four-width CPU generation",
    )
    cli.add_argument("--max-tokens", type=int, default=512, help="business generation cap")
    cli.add_argument(
        "--low-peak",
        action="store_true",
        help="tile native CPU attention and output projection without splitting batches",
    )
    cli.add_argument(
        "--max-groups",
        type=int,
        help="business batch attempts per arm this invocation, including warmup",
    )
    cli.add_argument(
        "--widths",
        type=int,
        choices=dataset.WIDTHS,
        nargs="+",
        help="business widths to advance this invocation",
    )
    cli.add_argument("--labels", type=Path)
    cli.add_argument(
        "--dataset",
        dest="dataset_name",
        choices=("business", "sft", "gsm8k", "longbenchv2"),
        default="business",
    )
    args = cli.parse_args(argv)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        HF_HUB_DISABLE_TELEMETRY="1",
        USE_TF="0",
        USE_FLAX="0",
    )
    sys.modules.setdefault("torch_npu", None)
    sys.modules.setdefault("acl", None)
    try:
        result = run(**vars(args), notify=lambda phase: print(phase, file=sys.stderr, flush=True))
        print(json.dumps(summary(result), indent=2, allow_nan=False))
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        ImportError,
        ArithmeticError,
    ) as error:
        cli.error(type(error).__name__ + " during local CPU verification")


if __name__ == "__main__":
    main()

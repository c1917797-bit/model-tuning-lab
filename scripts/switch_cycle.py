"""Two local checkpoints to a replayable result. CLI never starts a service or accelerator."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import switch_pair_auto as app
import switch_auto_review as review
from switch_trial import digest, require


def _publish(folder, row):
    import switch_cycle_patch as plugin

    proof = row["confirmation"]
    require(plugin.check(row) and row["action"] == "cpu_candidate_only", "unverified candidate")
    data = plugin.archive(proof["manifest"])
    pin = hashlib.sha256(data).hexdigest()
    require(pin == proof["archive_sha256"], "changed delivery")
    folder.mkdir(exist_ok=True)
    require(not folder.is_symlink() and app.files._plain(folder.lstat()), "linked archive folder")
    target = folder / (pin + ".zip")
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            src = Path(tmp.name)
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        try:
            if os.name == "nt":
                os.rename(src, target)
            else:
                os.link(src, target)
        finally:
            src.unlink(missing_ok=True)
    require(not target.is_symlink() and target.read_bytes() == data, "changed archived package")
    return dict(
        archive=target.name,
        archive_sha256=pin,
        manifest_sha256=digest(proof["manifest"]),
        enabled=False,
        npu_candidate=False,
    )


def _diagnosis(row):
    t = row.get("tuning", {})
    rows = [r for r in t.get("trials", []) if r.get("answer_match")]
    return [
        dict(
            config=r["config"],
            before=r["profiles"]["native"]["dominant"],
            after=r["profiles"]["candidate"]["dominant"],
            shifted=r["profiles"]["shifted"],
            margins=r["margins"],
            local_lower=r.get("calibration", {}).get("net_lower"),
            transfer_check=r.get("transfer_check"),
        )
        for r in rows
    ]


def run(source, target, out, *, rounds=1, plan_only=False, engine=None, **options):
    """Choose one backend. The engine is an in-process trusted object, never a CLI import."""
    require(
        type(rounds) is int and 1 <= rounds <= 16 and type(plan_only) is bool,
        "invalid CPU round limit",
    )
    base = app.inventory._local(out)
    if engine is not None:
        import switch_cycle_engine

        require(
            not plan_only and not options and rounds == 1 and type(engine) is dict,
            "cannot combine CPU options with an engine session",
        )
        args = dict(engine)
        inputs = args.pop("inputs")
        require(not {"source", "target"}.intersection(inputs), "duplicate model pair")
        return switch_cycle_engine.run(
            base, inputs=dict(inputs, source=source, target=target), **args
        )
    result = dict(
        scope="cpu_diagnostic",
        service_evidence=False,
        deployment_permitted=False,
        device_requested=False,
        business_quality_established=False,
        rounds=[],
        delivery=None,
    )
    if plan_only:
        roots = dict(source=app.inventory._local(source), target=app.inventory._local(target))
        _, jobs, _, screen, _ = app._prepare(roots)
        return dict(
            result,
            action=jobs["status"],
            cover=jobs["cover"],
            capacity=screen,
            review_required=jobs["review_required"],
            fixed_batch=jobs["fixed_batch_benchmark"],
        )
    if options.get("business"):
        require(
            options.get("max_groups") and options.get("event_timeout_s"),
            "specify a group budget and live deadline for fixed batches",
        )
    for _ in range(rounds):
        stored = app.run(source, target, base, cycle=True, **options)
        row = stored["record"]
        folder = base / digest(row["context"])
        report = review.review(folder, expect=stored["sha256"])["records"][-1]
        result["rounds"].append(dict(report, diagnosis=_diagnosis(row)))
        result.update(
            action=row["action"],
            cover=row["jobs"]["cover"],
            review_required=row["jobs"]["review_required"],
        )
        if row["action"] == "cpu_candidate_only":
            result["delivery"] = _publish(folder / "delivery", row)
            break
        if row["action"] != "retain_native" or options.get("business"):
            break
        # A previous negative starts a new independent search only if there are
        # untried configurations. Do not fill the budget with repeat controls.
        ctx = row["context"]
        observations, _ = app.tune._history(
            list(app._priors(app._records(folder, ctx))), ctx["threads"], digest(ctx), ctx["large"]
        )
        covered = {digest(r["config"]) for r in observations}
        if all(digest(c) in covered for c in app.tune._pool(ctx["threads"], ctx["large"])):
            break
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument(
        "--out", type=Path, default=Path.home() / ".cache" / "model-tuning-lab" / "cycle"
    )
    cli.add_argument(
        "--plan-only",
        action="store_true",
        help="verify inputs and solve coverage without loading models",
    )
    cli.add_argument("--rounds", type=int, default=1)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--labels", type=Path)
    cli.add_argument(
        "--dataset",
        dest="dataset_name",
        choices=("business", "sft", "gsm8k", "longbenchv2"),
        default="business",
    )
    cli.add_argument("--backend", choices=("auto", "native", "stream"), default="auto")
    cli.add_argument("--low-peak", action="store_true")
    cli.add_argument("--business-cpu", action="store_true", dest="business")
    cli.add_argument("--event-timeout-s", type=int)
    cli.add_argument("--max-groups", type=int)
    cli.add_argument("--widths", type=int, nargs="+", choices=app.dataset.WIDTHS)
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
        data = run(**vars(args))
        print(json.dumps(data, indent=2, allow_nan=False))
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        ImportError,
        ArithmeticError,
    ) as error:
        cli.error(type(error).__name__ + " during private local cycle")


if __name__ == "__main__":
    main()

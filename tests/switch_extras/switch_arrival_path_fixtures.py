"""Independent synthetic screening and instrumented receipts for arrival path tests."""

from contextlib import contextmanager
from unittest.mock import patch

from switch_arrival_devices_cases import export
import switch_arrival_pipeline_cases as pipeline


def _path(root, batch, kind, tag="path"):
    ranks = batch["arrival_steps"]["ranks"]
    files, clocks = export(root, batch, tag, kind, pad_ns=100)
    count = sum(map(len, batch["requests"]))
    first = [[] for _ in range(count)]
    last = [[] for _ in range(count)]
    host, deps = [], {}
    for i, step in enumerate(ranks[0]["steps"]):
        events = [f"d{r['rank']}_{i}" for r in ranks]
        at = min(r["steps"][i]["start_ns"] for r in ranks)
        launches = []
        for slot, prefill, _, emitted in step["slots"]:
            key = f"h{i}_{slot}"
            launches.append(key)
            host.append(
                dict(
                    id=key,
                    kind="launch",
                    thread=slot,
                    start_ns=at - 1000,
                    end_ns=at,
                    slots=[slot],
                    deps=last[slot].copy(),
                )
            )
            if prefill and emitted:
                first[slot] = events.copy()
            last[slot] = events.copy()
        for event in events:
            deps[event] = launches.copy()
    return dict(
        schema="switch-arrival-path/v1",
        synthetic=True,
        sample_id=batch["sample_id"],
        files=files,
        clocks=clocks,
        host=host,
        device_deps=deps,
        first=first,
        finishes=last,
    )


def build(test, root, kind="comm", *, site_source=None, decorate=None):
    """Inject only synthetic transport and activation data. Run both real collectors."""
    run = pipeline.ArrivalPipeline()
    test.addCleanup(run.doCleanups)
    run.setUp()
    f = run.f

    def collect(instrument):
        run.proofs.clear()
        active = {}

        @contextmanager
        def activate(arm, cfg, sid):
            active["arm"] = arm
            with run.activate(arm, cfg, sid) as proof:
                yield proof
            if instrument:
                batch = dict(proof, requests=active.pop("requests"), arm=arm)
                batch["arrival_path"] = _path(root, batch, "compute" if arm == "control" else kind)
                if decorate:
                    decorate(batch)
                proof["arrival_path"] = batch["arrival_path"]

        def capture(*args):
            rows = run.capture(*args)
            if instrument:
                active["requests"] = rows
                # The last arrival's two chunks nearly fill its first-token
                # window on all TP lanes. The stream still has the original TTFT.
                for rank in run.proofs[-1]["arrival_steps"]["ranks"]:
                    rank["steps"][7].update(start_ns=24_250_000, end_ns=25_150_000)
                    rank["steps"][8].update(start_ns=25_200_000, end_ns=25_980_000)
            elif len(run.proofs) > 2 and active["arm"] != "control":
                rows[0][1]["first_ms"] = 2.9
            return rows

        with patch.object(pipeline.evidence.arrival, "capture", capture):
            return pipeline.evidence.collect(
                f.case,
                f.policy,
                run.request,
                f.ref,
                activate,
                None,
                profile=f.profile,
                root=f.root,
                arrival_profile_root=root if instrument else None,
                arrival_site_source=site_source if instrument else None,
            )

    return dict(
        case=f.case,
        policy=f.policy,
        profile=f.profile,
        request=run.request,
        screen=collect(False),
        instrumented=collect(True),
    )

"""Replay a private TP patch observation against its three in-process rank snapshots."""

import switch_ascend_engine as engine
import switch_ascend_probe as probe
import switch_ascend_trace_merge as shards
import switch_ascend_trace_rpc as rpc
import switch_patch_parity as parity
from switch_trial import digest, require
from switch_tuning import bound_sha


def _process(contract, raw, case, tp):
    before, after = raw["before"], raw["after"]
    require(
        before.keys() == after.keys() == {"process", "ranks"}
        and digest(before["process"]) == digest(after["process"]),
        "different process after patch release",
    )
    process = before["process"]
    path = process["observed"]["settings"]["model"]
    stops = contract["stop_ids"]
    require(
        type(path) is str
        and path
        and digest(path) == contract["model_path_sha256"]
        and type(stops) is list
        and stops
        and all(type(i) is int and i >= 0 for i in stops)
        and len(set(stops)) == len(stops)
        and type(process["eos"]) is int
        and process["eos"] in stops
        and bound_sha(contract["template_sha256"])
        and type(process["pid"]) is int
        and process["pid"] > 0,
        "different target, EOS or frontend identity",
    )
    opts = engine.engine_args(path, case["baseline"], case.get("chunked_prefill", True), tp)
    policy = dict(
        graph_mode="NONE",
        kv_cache_memory_bytes=opts["kv_cache_memory_bytes"],
        mamba_cache_mode="none",
        scheduled_tokens=opts["max_num_batched_tokens"],
    )
    require(
        not engine.sync_issues(opts)
        and digest(process)
        == digest(
            dict(
                pid=process["pid"],
                template_sha256=contract["template_sha256"],
                eos=process["eos"],
                observed=dict(settings=opts, graph_mode="NONE", policy=policy),
                rank_policy_sha256=process["rank_policy_sha256"],
            )
        ),
        "different patch frontend configuration",
    )
    return policy, process


def _snapshots(contract, raw, case, sample, active):
    """Reconstruct startup policies and all three snapshots using the same ordered processes."""
    tp = case["baseline"]["tp"]
    policy, process = _process(contract, raw, case, tp)
    settings = probe.expected_settings(contract["settings"])
    source = contract["worker_pins"]
    before, live, after = raw["before"]["ranks"], raw["active"], raw["after"]["ranks"]
    require(
        all(type(rows) is list and len(rows) == tp for rows in (before, live, after))
        and source.keys() == {"worker", "runner"}
        and all(map(bound_sha, source.values())),
        "incomplete patch rank inventory",
    )
    clock = before[0]["clock_sha256"]
    require(bound_sha(clock), "missing worker clock")
    seen = {clock, sample, contract["patch_sha256"], *source.values(), *contract["pins"].values()}
    devices, pids, startup = set(), {process["pid"]}, []
    workers = []
    for i, rows in enumerate(zip(before, live, after)):
        pid, device = rows[0]["pid"], rows[0]["device"]
        require(
            type(pid) is int
            and pid > 0
            and pid not in pids
            and type(device) is int
            and 0 <= device < tp
            and device not in devices,
            "duplicate rank process or logical device",
        )
        devices.add(device)
        pids.add(pid)
        where = dict(rank=i, world=tp, lane=i, replica=0, stage=0, device=device)
        shared = dict(pid=pid, settings=settings, policy=policy, source=source)
        startup.append(dict(where=where, **shared))
        for row, patch in zip(rows, (None, active, None)):
            state = dict(
                **where,
                **shared,
                clock_sha256=clock,
                sample_sha256=sample,
                patch_sha256=patch,
                probe_sha256=contract["pins"]["rank"],
            )
            pin = row["activation_sha256"]
            require(
                bound_sha(pin)
                and pin not in seen
                and digest(row)
                == digest(dict(state, state_sha256=digest(state), activation_sha256=pin)),
                "changed patch worker, policy, activation or rollback",
            )
            seen.add(pin)
        workers.append(rows[1]["state_sha256"])
        require(
            raw["observation"]["ranks"][i]["device"] == f"npu:{device}",
            "observation from a different rank device",
        )
    require(
        process["rank_policy_sha256"] == digest(startup)
        and not seen.intersection(
            row["state_sha256"] for rows in (before, live, after) for row in rows
        ),
        "different startup policy or reused activation identity",
    )
    return clock, workers


def verify(contract, raw):
    """Return the common worker clock. The lease clock uses a separate identity."""
    try:
        ticket = contract["ticket"]
        case, spec, _ = parity._contract(ticket)
        layout = shards.make_layout(case)
        permit = raw["operation"]["permit"]
        sample = digest(permit)
        active = ticket["patch_sha256"] if permit["arm"] == "enabled" else None
        require(
            digest(contract["settings"])
            == digest(
                dict(
                    case["baseline"],
                    chunked_prefill=case.get("chunked_prefill", True),
                )
            )
            and contract["patch_sha256"] == ticket["patch_sha256"]
            and permit["arm"] in parity.ARMS
            and permit["patch_sha256"] == permit["binding_sha256"] == active
            and permit["pins"] == contract["pins"] == rpc.pins()
            and permit["ticket_sha256"] == digest(ticket)
            and permit["layout_sha256"] == digest(layout)
            and type(permit["tp"]) is int
            and permit["tp"] == layout["tp"]
            and permit["weights_sha256"] == spec["weights_sha256"]
            and bound_sha(permit["runtime_sha256"]),
            "unbound patch-state permit",
        )
        data, rid = raw["observation"], raw["request_id"]
        parity._verify(data, case, spec, contract["pins"]["observer"], set())
        clock, workers = _snapshots(contract, raw, case, sample, active)
        job = dict(
            internal=data["internal"],
            sample=sample,
            workers=workers,
            layout=layout,
            pins=permit["pins"],
            prompt_ids=ticket["prompt_ids"],
            spec=spec,
            permit=permit,
            patch_sha256=ticket["patch_sha256"],
        )
        require(
            type(rid) is str
            and rid.strip()
            and probe._actual_id(data["internal"], {rid}) == rid
            and data["workers"] == workers
            and data["job_sha256"] == digest(job),
            "request, workers or observed patch job differ",
        )
        return clock
    except (AttributeError, IndexError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("malformed patch activation") from exc

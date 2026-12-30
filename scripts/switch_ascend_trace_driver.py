"""One deterministic V1 request. Synchronous worker RPCs bracket each actual forward."""

import switch_ascend_probe as probe
import switch_ascend_trace_merge as shards
import switch_ascend_trace_rpc as rpc
import switch_state_trace as contract
from switch_trial import digest, require
from switch_tuning import bound_sha


def _step(engine, rid, ids, tokens, total):
    rows = engine.step()
    require(len(rows) == 1, "missing or interleaved request step")
    row = rows[0]
    last = len(tokens) + 1 == total
    require(
        row.request_id == rid
        and list(row.prompt_token_ids) == ids
        and row.num_cached_tokens == 0
        and row.finished is last
        and len(row.outputs) == 1,
        "foreign, cached, padded or prematurely stopped state request",
    )
    out = row.outputs[0]
    current = list(out.token_ids)
    require(
        out.index == 0
        and len(current) == len(tokens) + 1
        and current[:-1] == tokens
        and type(current[-1]) is int
        and out.finish_reason == ("length" if last else None)
        and out.stop_reason is None,
        "changed cumulative output or invalid state stop",
    )
    tokens.append(current[-1])
    return tokens[-1]


def _workers(session, sample, tp):
    rows = probe.inspect_workers(
        session["engine"],
        sample_sha256=sample,
        worker_pins=session["worker_pins"],
        timeout_s=session["timeout_s"],
    )
    require(
        len(rows) == tp
        and len({r["pid"] for r in rows}) == tp
        and {r["device"] for r in rows} == set(range(tp))
        and all(
            r["stage"] == r["replica"] == 0
            and r["lane"] == r["rank"] == i
            and r["world"] == tp
            and r["patch_sha256"] is None
            for i, r in enumerate(rows)
        ),
        "invalid TP process group",
    )
    return [r["state_sha256"] for r in rows]


def _call(session, action, job, count, runs=None, token=None):
    rows = probe.rpc(
        session["engine"], rpc.dispatch, action, job, token, timeout_s=session["timeout_s"]
    )
    rows = probe._ordered(rows, len(job["workers"]))
    owner = digest(job)
    require(
        all(
            row["owner"] == owner
            and row["action"] == action
            and row["count"] == count
            and row["state_sha256"] == job["workers"][i]
            and bound_sha(row["run_id"])
            for i, row in enumerate(rows)
        ),
        "stale rank or detached observer",
    )
    actual = [row["run_id"] for row in rows]
    require(
        len(set(actual)) == len(actual) and (runs is None or runs == actual),
        "reused or changed TP run",
    )
    return rows


def observe(session, permit, ticket):
    case = ticket["case"]
    layout = shards.make_layout(case)
    spec = ticket["integration_request"]["state_probe"]
    ids = list(ticket["prompt_ids"])
    total = 1 + spec["decode_steps"]
    tp = layout["tp"]
    engine, rid = session["engine"], session["request_id"]
    require(
        session["fresh"] is True
        and session["released"] is False
        and all(
            session[k] == permit[k]
            for k in ("runtime_sha256", "weights_sha256", "binding_sha256", "arm")
        )
        and type(rid) is str
        and rid
        and bound_sha(session["activation_sha256"])
        and digest(layout) == permit["layout_sha256"]
        and tp == permit["tp"]
        and permit["pins"] == rpc.pins()
        and digest(ticket) == permit["ticket_sha256"],
        "unbound state activation or observer",
    )
    sample = digest(permit)
    workers = _workers(session, sample, tp)
    params = engine.sampling_factory(
        n=1,
        temperature=0,
        seed=0,
        max_tokens=total,
        ignore_eos=True,
        detokenize=False,
        stop=None,
        output_kind="CUMULATIVE",
    )
    tokens, steps = [], []
    job = None
    try:
        internal = engine.add_request(rid, {"prompt_token_ids": ids}, params)
        require(
            type(internal) is str and probe._actual_id(internal, {rid}) == rid,
            "unknown V1 request mapping",
        )
        job = dict(
            internal=internal,
            sample=sample,
            workers=workers,
            layout=layout,
            pins=permit["pins"],
            prompt_ids=ids,
            spec=spec,
        )
        opened = _call(session, "install", job, 0)
        runs = [r["run_id"] for r in opened]
        for i in range(total):
            require(engine.has_unfinished_requests() is True, "missing actual engine request")
            token = _step(engine, rid, ids, tokens, total)
            require(0 <= token < spec["vocab_size"], "token out of range")
            rows = _call(session, "sample", job, i + 1, runs, token)
            step = rows[0]["step"]
            require(
                step["token_sha256"] == digest([token])
                and all(digest(r["step"]) == digest(step) for r in rows),
                "TP disagreement on logical states, hidden data, logits or sample",
            )
            contract._step(step, i, case, spec, steps[-1] if steps else None, paged=True)
            steps.append(step)
        require(engine.has_unfinished_requests() is False, "state request did not drain")
        closed = _call(session, "release", job, total, runs)
        records = [row["observation"] for row in closed]
        require(
            all(
                r["scope"] == "device_capture"
                and r["complete"] is True
                and r["released"] is True
                and r["run_id"] == runs[i]
                and r["state_sha256"] == workers[i]
                and r["rank"] == i
                and r["worker_sha256"] == job["pins"]["observer"]
                and r["request_sha256"] == digest(internal)
                and r["steps_sha256"] == digest(steps)
                and r["frames"] == len(spec["layer_types"]) * (2 * total - 1)
                and bound_sha(r["mapping_sha256"])
                for i, r in enumerate(records)
            )
            and _workers(session, sample, tp) == workers,
            "incomplete TP release or changed workers",
        )
    except BaseException:
        try:
            if job is not None:
                probe.rpc(engine, rpc.dispatch, "abort", job, None, timeout_s=session["timeout_s"])
        finally:
            if engine.has_unfinished_requests():
                engine.abort_request(rid)
        raise
    return dict(
        scope="device_capture",
        run_id=digest(runs),
        steps=steps,
        workers=workers,
        ranks=records,
        job_sha256=digest(job),
        complete=True,
        released=True,
    )

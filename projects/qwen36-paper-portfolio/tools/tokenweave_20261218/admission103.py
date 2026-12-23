"""Reopen the S71 diagnostic, never a service. python3 -B admission103.py D

Only first57.py needs to be beside this file. D points at the original host's
evidence tree, with both MAIN owners one level above. Do not copy raw files.
Exit 0 means the readback completed. The original rejection remains in force.
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import first57 as f
from first57 import KEYS, MEASURED, need, pinned


J = "tw71-cycles.6JbWRMQw"
X = "tw71-read.ziXfSYq9"
B = ("tw71-c64.iDbdnObf", "Bobs", J,
     "3559daee1e3de204cd7c679fff2ee9d2de2fa2da47035fa5fc20dd86766220e2")
REPORT = "3d9cbf80e599053b246f8b9162a91e07105348dff9f2c4b026ed51f5d9cc5268"
SOURCES = ("900d9817de335d63bba32b859fe06d3dc7cff8a8870db1f6e698214b6d11a1bb",
           "23d3dc90fb3069da96c82cba19f43e8c2cc884e281bf08cf52fd49ca0573a59c")


def reports(d):
    a = f.BIND["native38"]
    native = json.loads(pinned(d/a[2]/a[4], a[5]))
    doc = json.loads(pinned(d/X/"report.json", REPORT))
    stage = d/J
    pinned(stage/"launch.sha256", "52c0ef26448b1b2fc3dc08e0f1809765f25d063547f42ebb7dee67377b972723")
    need((stage/"relay71/exit").read_bytes() == (stage/"Bobs.exit").read_bytes() == b"1\n"
         and (stage/"Bobs.json").read_bytes() == b""
         and doc["original_exit"] == 1 and doc["diagnosis_exit"] == 2
         and doc["recovery_only"] and not doc["formal"] and not doc["gates"]["same_observer_source"]
         and doc["control"] == native["owner"] == a[0] and doc["owner"] == B[0]
         and tuple(doc["state"]["observer_sources"]) == SOURCES, "original verdict")
    return native["observed"], doc["observed"], doc["state"]


def read_arm(root, cases, plan, summary, p, obs):
    # Keep the actual layout and sampler events from the existing S57 bind.
    # Its SSE, four-rank projection, observer, PID and source checks still run.
    capture = {}

    def bind(frames, *args):
        bound = obs.bind(frames, *args)
        need(not capture and list(bound[0]) == list(cases), "sampler request order")
        capture.update(layout=[frame["rows"] for frame in frames], events=list(bound[0].values()))
        return bound

    reader = NS(**dict(vars(obs), bind=bind))
    first, proj = f.observe(root, cases, plan, summary, p, reader)
    return NS(rows=dict(zip(KEYS, cases.values())), first=first, proj=proj, **capture)


def reopen(d, spec, source, summary, p, obs):
    owner, role, stage, seal = spec[:4]
    parent = d.parent/owner
    root = parent/role
    listing = d/stage/("Bobs.evidence" if role == "Bobs" else owner+".evidence")
    need(not any(x.is_symlink() for x in (d/stage, parent, root)), "linked owner or stage")
    pinned(listing, seal)
    obs.svc.closed(parent)
    obs.svc.check_list(parent, listing, full=True)
    read = obs.fc.read
    plan = read(root/"ENTRY_PLAN.json")
    need(read(root/"cleanup.json") == dict(pid=read(root/"pid.json")["pid"], server_exit=0)
         and plan["plugin_hashes"]["tw_observe.py"] == source, "receipt or observer")
    cases = f.transport(root, obs)
    side = read_arm(root, cases, plan, summary, p, obs)
    need(submit(side) == summary["http_submit_order"] and worker(side) == summary["first_seen_worker"],
         "client or worker order drift")
    return side


def submit(side):
    return sorted(MEASURED, key=lambda k: side.rows[k]["submit"])


def worker(side):
    return sorted(MEASURED, key=lambda k: side.first[k]["worker"])


def frame(side, step):
    # Map prompt digests back to frozen request names. Never export a digest.
    names = {side.first[k]["prompt"]: k for k in KEYS}
    need(len(names) == len(KEYS) and 1 <= step <= len(side.layout), "frame domain")
    rows = [(names[k], start, q, n) for k, start, q, n in side.layout[step-1]]
    need(len(rows) == len({row[0] for row in rows}) and
         all(type(x) is int and x >= 0 for row in rows for x in row[1:]), "frame shape")
    return rows


def contrast(a, b):
    left = {key: span for key, *span in a}
    right = {key: span for key, *span in b}
    shared = left.keys() & right.keys()
    return dict(A=a, B=b, same_members=left.keys() == right.keys(),
                only_A=sorted(left.keys()-shared), only_B=sorted(right.keys()-shared),
                reordered_shared=[k for k in left if k in shared] != [k for k in right if k in shared],
                changed_span_or_draft=sorted(k for k in shared if left[k] != right[k]),
                same_shape=[r[2:] for r in a] == [r[2:] for r in b],
                query_rows=[sum(r[2] for r in batch) for batch in (a, b)])


def trajectory(a, b, state, sealed):
    def decisions(side):
        return state._decisions(dict(layout=side.layout, events=side.events,
                                     rows=[side.rows[k] for k in KEYS]))

    ad, ao = decisions(a)
    bd, bo = decisions(b)
    first = state._first
    indices = dict(layout_first=first(a.layout, b.layout), drafts_first=first(ad, bd),
                   output_or_event_first=first(ao, bo))
    need(all(sealed[k] == v for k, v in indices.items()), "S71 step mismatch")
    step = indices["layout_first"]
    need(step and step <= indices["drafts_first"] and step <= indices["output_or_event_first"]
         and sealed["matched_through_step"] == step-1, "not layout first")
    prior = [i for batch in ao[:step-1] for i, _, _ in batch]
    need(len(prior) == sealed["comparable_committed"] == 1024 and all(i < 2 for i in prior),
         "warmup coverage")
    change = contrast(frame(a, step), frame(b, step))
    need(change["A"] != change["B"], "canonical layout")
    return dict(**indices, first_layout=change, prior_warmup_outputs=len(prior), prior_measured_outputs=0,
                first_submit_rank=first(submit(a), submit(b)), first_worker_rank=first(worker(a), worker(b)),
                submit_ties=[len({s.rows[k]["submit"] for k in MEASURED}) < 32 for s in (a, b)])


def report(a, b, state, sealed):
    need(all(a.rows[k]["cached"] == b.rows[k]["cached"] and
             a.first[k]["prompt"] == b.first[k]["prompt"] for k in KEYS), "APC or input drift")
    need(all(f.first_difference(a.rows[k], b.rows[k]) is None for k in KEYS[:2]), "warmup mismatch")
    timeline = trajectory(a, b, state, sealed)
    pairs = {k: f.pair(a, b, k) for k in MEASURED}
    totals = f.aggregate(pairs)
    different = sum(x != y for k in MEASURED for x, y in zip(a.rows[k]["ids"], b.rows[k]["ids"]))
    need(different == sealed["differing_positions"]["ids"], "position count")
    rows = {}
    for k, q in pairs.items():
        rows[k] = [*[submit(s).index(k)+1 for s in (a, b)], *[worker(s).index(k)+1 for s in (a, b)],
                   *[s.proj[k, 0]["loc"]["step"] for s in (a, b)],
                   q["same"]["cuts"], q["same"]["logical_context"], q["at_zero"]["first"],
                   q["first_changed_anchor"], q["first_stage"], len(q["reduction_only"]),
                   q["same_hidden"], q["same_logits"], q["first_output_diff"]]
    return dict(diagnostic_only=True, formal=False, numerical_gate_passed=False, causal_attribution=False,
                performance_credit=False, original_exit=1, diagnosis_exit=2, observer_source_equal=False,
                scope="S38 native / S71 observed only. Layer 0 O projection, 12 sparse anchors per request.",
                limits="No S53 timing, full state, reduction tree or isolated causal attribution.",
                indexing="Steps, ranks in arrival order and outputs start at 1. Prompt positions start at 0.",
                frame_columns=["request", "start", "query_rows", "draft_count"],
                timeline=timeline, aggregate=totals, differing_measured_positions=different,
                row_columns=["submit_A", "submit_B", "worker_A", "worker_B", "zero_step_A", "zero_step_B",
                             "same_cuts", "same_logical_context", "stage_at_zero", "first_changed_anchor",
                             "first_stage", "reduction_only_count", "same_first_hidden", "same_first_logits",
                             "first_output_diff"], rows=rows)


def run(d):
    left, right, sealed = reports(d)
    p, obs = f.readers(d/"tw19wd", d/"tw22paper")
    path = d/f.W/"state38.py"
    pinned(path, "27a42eda51a97c1485c0bea3d45f8104c5cae670e332d523c0919cf50a976540")
    sys.path.insert(0, str(path.parent))
    import state38
    need(Path(state38.__file__).resolve() == path, "reader origin")
    a = reopen(d, f.BIND["native38"], SOURCES[0], left, p, obs)
    b = reopen(d, B, SOURCES[1], right, p, obs)
    out = report(a, b, state38, sealed)
    need(out["aggregate"]["exact_512"] == 5, "S71 exact count")
    return out


def main():
    try:
        need(len(sys.argv) == 2, "one evidence root required")
        output = run(Path(sys.argv[1]).resolve(strict=True))
        print(json.dumps(output, sort_keys=True, allow_nan=False, separators=(",", ":")))
        return 0
    except Exception as exc:
        trace = exc.__traceback__
        while trace.tb_next:
            trace = trace.tb_next
        # No exception messages, request payloads, private keys or host paths.
        print(json.dumps(dict(status="incomplete_evidence", formal=False, error=type(exc).__name__,
                              line=trace.tb_lineno, source=Path(trace.tb_frame.f_code.co_filename).name)))
        return 3


if __name__ == "__main__":
    raise SystemExit(main())

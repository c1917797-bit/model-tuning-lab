"""Read-only Q64 APC supplement to first22. Never admits an arm to an experiment.

Run beside first22.py with its unchanged helpers and frozen prompts:
  python3 -B apc22.py --helpers H --frozen F --owner A [--other A2|B --other-role Aobs|Bobs]
Exit 2 preserves any frozen APC rejection or observed pair divergence.
"""
import argparse
from collections import Counter
from copy import copy
import json
from pathlib import Path
from types import SimpleNamespace

import first22 as launch
import free_compare as fc
from first22 import private, first, obs
from q64_audit import check, digest, read

L = 65536
KEYS = fc.KEYS
FOCUS = ("request-01", "request-04", "request-15", "request-26")


def cached(receipt):
    usage, = receipt["usage"]
    value = usage["prompt_tokens_details"]["cached_tokens"]
    check(usage["prompt_tokens"] == L and usage["completion_tokens"] == 512
          and type(value) is int and 0 <= value < L, "missing or invalid cache counter")
    return value


def case(folder, summary, length, measured):
    """First run the frozen check. Permit deeper observation only on a proven APC-only discrepancy."""
    check(length == L and fc.INPUTS[L][2] == 0 and measured == (folder.name in KEYS[2:]),
          "unexpected request scope")
    count = cached(read(folder/"receipt.json"))
    try:
        row = fc.case(folder, summary, length, measured)
        check(count == 0, "observed cache not rejected")
    except ValueError as exc:
        if not (measured and count and str(exc) == "raw response or APC"):
            raise
        # A private verifier binds the wire count to the independently read
        # receipt. All other checks, including measured=True, remain active.
        actual = {L: (*fc.INPUTS[L][:2], count)}
        row = private(fc.case, INPUTS=actual)(folder, summary, length, measured)
    check(row["cached"] == count, "receipt vs SSE cache")
    return row


def prefix(left, right):
    return next((i for i,(a,b) in enumerate(zip(left,right)) if a != b), min(len(left),len(right)))


def donors(prompts, layout, counts):
    """Require a compatible earlier rank-confirmed prefill, never infer a physical cache owner."""
    check(len(prompts) == len(counts) == 34 and all(len(p) == L for p in prompts),
          "prompt coverage")
    history = {obs.token_hash(p): [] for p in prompts}
    check(len(history) == 34, "duplicate prompts")
    for step, frame in enumerate(layout, 1):
        for key, start, q, draft in frame:
            if start < L:
                check(not draft and q > 0 and start+q <= L, "invalid prefill")
                history[key].append((step, start, start+q))
    paths = list(history.values())
    for i, path in enumerate(paths):
        check(path and path[0][1] == counts[i] and path[-1][2] == L
              and all(x[2] == y[1] and x[0] < y[0] for x,y in zip(path,path[1:])),
              "APC start or coverage")
    evidence = {}
    for i, hit in enumerate(counts):
        if not hit:
            continue
        step = paths[i][0][0]
        prior = []
        for j, p in enumerate(prompts):
            if i == j:
                continue
            common = prefix(prompts[i], p)
            if common < hit:
                continue
            ready = next((s for s, _, end in paths[j] if s < step and end >= hit), None)
            if ready is not None:
                prior.append(dict(key=KEYS[j], common_prefix=common, covered_by_step=ready,
                                  prior_cached=counts[j], last_prefill_step=paths[j][-1][0]))
        check(prior, "no earlier compatible donor for "+KEYS[i])
        evidence[KEYS[i]] = dict(cached_tokens=hit, first_step=step,
                                 uncached_rows=L-hit, compatible_prior=prior)
    return dict(hits=evidence, shared_15_26=prefix(prompts[17], prompts[28]),
                cache_block_owner_proven=False)


def counters(rows, engine, pressure):
    check(len(rows) == 34 and all(type(r["cached"]) is int and 0 <= r["cached"] < L
                                 for r in rows), "malformed cache evidence")
    counts = [r["cached"] for r in rows]
    hits = sum(counts[2:])
    check(counts[:2] == [0,0] and engine["warmup_context_rows"] == 2*L
          and engine["context_rows"] == 32*L-hits and engine["excess_context_rows"] == 0,
          "uncached prefill row accounting")
    check(pressure["apc_hits"] == hits and pressure["apc_queries"] == 32*L,
          "pressure vs wire cache totals")
    return dict(nominal_measured_rows=32*L, measured_cached=hits,
                observed_context_rows=engine["context_rows"],
                warmup_context_rows=engine["warmup_context_rows"],
                apc_queries=pressure["apc_queries"], apc_hits=pressure["apc_hits"],
                original_zero_apc_rejected=[k for k,c in zip(KEYS,counts) if c])


def inspect(ctx, owner, role):
    """Local namespaces only. The original owner, launcher and acceptance path stay intact."""
    check(role in ("Aobs","Bobs") and ctx.length == L, "Q64 observer required")
    owner = owner.resolve(strict=True)
    root = owner/role
    check(not root.is_symlink() and not (root/"q38_wave").exists()
          and set((root/"q38_observe").iterdir()) == {root/"q38_observe"/f"sample-{r}.jsonl"
                                                     for r in range(4)}, "unexpected observer files")
    engine = {}
    checked = {}

    def wire(folder, summary, length, measured):
        check(folder.name not in checked, "duplicate request")
        checked[folder.name] = case(folder, summary, length, measured)
        return checked[folder.name]

    def geometry(log, nominal):
        check(nominal == 32*L and list(checked) == KEYS and not engine, "engine scope")
        actual = nominal-sum(checked[k]["cached"] for k in KEYS[2:])
        engine.update(ctx.cap.geometry(log, actual))
        return engine

    # Preserve the entry plan, site pins, four-rank trace, actual sampler rows,
    # MTP packets, pressure, depth and first-emission auditors without reimplementing them.
    fc_view = SimpleNamespace(KEYS=KEYS, INPUTS=fc.INPUTS, case=wire, sha=fc.sha, FRAME=fc.FRAME)
    local_obs = SimpleNamespace(arm=private(obs.arm, fc=fc_view), svc=obs.svc)
    view = copy(ctx)
    view.cap = SimpleNamespace(geometry=geometry, command=ctx.cap.command, pressure=ctx.cap.pressure)
    arm, detail = private(launch.inspect, obs=local_obs)(view, owner, role)
    rows, summary = arm["rows"], arm["summary"]
    metrics = counters(rows, engine, summary["pressure"])
    counts = [r["cached"] for r in rows]
    evidence = donors(ctx.prompts, arm["layout"], counts)
    check(sum(c for _,c,_,_ in arm["steps"]) == metrics["observed_context_rows"],
          "worker prefill total")
    check(len(detail["records"]) == 34 and sum(len(r["ids"]) for r in rows) == 34*512,
          "endpoint coverage")
    check(len({(v["logits"]["width"],v["logits"]["dtype"]) for v in detail["records"].values()}) == 1,
          "inconsistent logit ABI")
    for key, prompt in zip(KEYS, ctx.prompts):
        check(detail["records"][key]["prompt"] == obs.token_hash(prompt), "request/hidden mismatch")
    report = dict(role=role, owner=owner.name, trace_sha256=detail["trace_sha256"],
                  observed=summary, cache={**metrics, **evidence}, first_rows=len(detail["records"]),
                  original_apc_rejected=bool(metrics["original_zero_apc_rejected"]),
                  first_row_focus={k:focus(detail["records"][k]) for k in FOCUS})
    if role == "Bobs":
        report["rows_without_prior_coverage"] = sorted(
            set(summary["geometry"]["eligible_rows"])-set(ctx.proof["selected_rows"]))
    return arm, detail, report


def focus(record):
    return dict(step=record["step"], slot=record["slot"], offset=record["offset"],
                query_rows=record["query_rows"], flat=record["flat"], width=record["width"],
                chunks=[x[1] for x in record["history"]], margin=record["margin"],
                picked=first._picked(record), hidden_sha256=record["hidden"]["sha256"],
                logits_sha256=record["logits"]["sha256"])


def native(ctx):
    """The uninstrumented A1 data were independently reopened in first22.setup()."""
    check(len(ctx.raw) == 34, "native response count")
    rows = []
    for key, r in zip(KEYS, ctx.raw):
        check(r["key"] == key and cached(r) == 0, "native cache/identity drift")
        rows.append(dict(request=r["request_sha256"], cached=0, ids=r["output_token_ids"]))
    return rows


def compare(left, right, probes=None):
    """By frozen request, not server slot. No raw identifiers, tokens or tensors in the report."""
    check(len(left) == len(right) == 34, "pair length")
    if probes:
        x, y = probes
        check(all(x[k] != y[k] for k in ("owner","trace_sha256","sse_set_sha256")),
              "non-independent observer runs")
    records, groups = {}, {}
    for i, (k, a, b) in enumerate(zip(KEYS, left, right)):
        check(a["request"] == b["request"] and len(a["ids"]) == len(b["ids"]) == 512,
              "unequal request or missing outputs")
        pos = fc.first_diff(a["ids"], b["ids"])
        flags = dict(same_first_token=pos != 1, same_all_tokens=pos is None,
                     same_cached=a["cached"] == b["cached"])
        if probes:
            p, q = (r["records"][k] for r in probes)
            check(p["request"] == q["request"] == a["request"] and p["prompt"] == q["prompt"]
                  and (p["choice"] == q["choice"]) == flags["same_first_token"]
                  and all((p[h]["width"],p[h]["dtype"]) == (q[h]["width"],q[h]["dtype"])
                          for h in ("hidden","logits")), "probe/HTTP drift")
            flags.update(same_hidden=p["hidden"] == q["hidden"], same_logits=p["logits"] == q["logits"],
                         same_raw_top1=p["top1"] == q["top1"], same_margin=p["margin"] == q["margin"],
                         same_chunks=[s[:2] for s in p["history"]] == [s[:2] for s in q["history"]],
                         same_prefill_placement=p["history"] == q["history"],
                         same_last_placement=all(p[t] == q[t] for t in
                             ("slot","offset","flat","shape","q","start","score_rows")))
        matched = sum(t == u for t,u in zip(a["ids"], b["ids"]))
        records[k] = dict(cached=[a["cached"],b["cached"]], first_difference=pos,
                          matched_tokens=matched, **flags)
        for group in (["warmups"] if i < 2 else ["measured", "same_apc" if flags["same_cached"] else "changed_apc"]):
            counts = groups.setdefault(group, Counter())
            counts.update(flags)
            counts.update(requests=1, matched_tokens=matched, total_tokens=512)
    return dict(counts=groups, per_request=records, focus={k:records[k] for k in FOCUS})


def report(ctx, owner, other=None, other_role="Aobs"):
    base = native(ctx)
    a, x, left = inspect(ctx, owner, "Aobs")
    result = dict(length=L, bs=32, output=512, A1=ctx.baseline, left=left,
                  native_vs_left=compare(base, a["rows"]), diagnostic_only=True,
                  numerical_gate_passed=False, formal_performance=False, causal_attribution=False,
                  original_apc_rejected=left["original_apc_rejected"], token_base=1,
                  step_base=1, slot_base=0, prior_boundary=ctx.proof,
                  source_sha256={Path(p).name:digest(p) for p in
                    (__file__,launch.__file__,first.__file__,obs.__file__,fc.__file__,launch.depth.__file__)})
    rejected = result["original_apc_rejected"]
    if other is not None:
        b, y, right = inspect(ctx, other, other_role)
        check(a["pid"] != b["pid"] and a["release"] != b["release"], "repeated service")
        pair = compare(a["rows"], b["rows"], (x,y))
        result.update(right=right, native_vs_right=compare(base,b["rows"]), left_vs_right=pair,
                      original_apc_rejected=rejected or right["original_apc_rejected"])
        rejected = (result["original_apc_rejected"] or bool(right.get("rows_without_prior_coverage"))
                    or pair["counts"]["measured"]["same_all_tokens"] != 32
                    or pair["counts"]["warmups"]["same_all_tokens"] != 2)
    return result, 2 if rejected else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--helpers", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--owner", type=Path, required=True)
    p.add_argument("--other", type=Path)
    p.add_argument("--other-role", choices=("Aobs","Bobs"), default="Aobs")
    a = p.parse_args()
    check(a.other is not None or a.other_role == "Aobs", "missing second owner")
    ctx = launch.setup(a.helpers.resolve(strict=True), a.frozen.resolve(strict=True))
    out, rc = report(ctx, a.owner, a.other, a.other_role)
    print(json.dumps(out, sort_keys=True, allow_nan=False, separators=(",",":")))
    raise SystemExit(rc)


if __name__ == "__main__":
    main()

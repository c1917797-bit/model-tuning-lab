"""Audit archived Q32 timing assumptions and exercise the scheduling hook on CPU."""
from argparse import ArgumentParser
import hashlib
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace as NS
from math import ceil, isfinite

from ppas_probe import MAX, CAP, check, run_step, under_pressure


REPORT = (Path(__file__).resolve().parents[3] / "hypic-paper-ascend-20261209"
          / "reports" / "HYPIC_BS32_ORDER_AND_BUDGET.md")
DIGEST = "166eab7f466da3502a16784909c1f9c086779f16053e0ff1044075b67e6ad40c"


def budget(wall, context, full, other, unassigned):
    check(all(isfinite(v) and v > 0 for v in (wall, context, full, other, unassigned)), "bad times")
    check(abs(context + full + other + unassigned - wall) < 0.002, "broken wall partition")
    needed = wall * 30 / 130
    unchanged = wall - context
    usable = context - needed
    check(usable > 0, "context cannot cover target")
    return dict(wall_s=wall, context_s=context, rest_s=round(unchanged, 6),
                target_wall_s=round(wall - needed, 6), net_required_s=round(needed, 6),
                context_only_max_s=round(usable, 6),
                context_only_min_speedup=round(context / usable, 6),
                context_only_cut_pct=round(100 * needed / context, 5),
                same_73_steps_save_ms=round(needed * 1000 / 73, 4),
                prompt_rows_if_16128_apc=32 * (32768 - 16128),
                all_capped_hypothetical_min_steps=ceil(32 * (32768 - 16128) / CAP),
                all_capped_hypothetical_max_ms_per_step=round(
                    usable * 1000 / ceil(32 * (32768 - 16128) / CAP), 4),
                context_if_rest_saves_5s=round(usable + 5, 6),
                context_if_rest_costs_5s=round(usable - 5, 6),
                hypothetical_context_free_gain_pct=round(100 * context / unchanged, 4))


def archived():
    raw = REPORT.read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == DIGEST, "recheck historical source before changing pin")
    result = {}
    for line in raw.decode().splitlines():
        if line.startswith(("| A1 |", "| A2 |")):
            name, *data = [x.strip() for x in line.strip("|").split("|")]
            c, f, o, u, wall = map(float, data)
            result[name] = budget(wall, c, f, o, u)
    check(sorted(result) == ["A1", "A2"], "missing timing table")
    return result


def self_test():
    check(not under_pressure(1, 4) and not under_pressure(4, 0)
          and under_pressure(2, 1), "pressure policy")
    make = lambda name, pos: NS(request_id=name, num_computed_tokens=pos, num_prompt_tokens=32768)
    d, p, w = make("decode", 32768), make("partial", 16128), make("waiting", 0)

    def align(r, n, local=0, external=0):
        pos = r.num_computed_tokens + local + external
        return n if pos + n >= 32768 else n // 896 * 896

    class Fake:
        _mamba_block_aligned_split = staticmethod(align)

    s = Fake()
    vars(s).update(running=[p, d], waiting=[w], skipped_waiting=[], connector=None,
                   ec_connector=None, max_num_scheduled_tokens=MAX, num_spec_tokens=1,
                   need_mamba_block_aligned_split=True,
                   cache_config=NS(block_size=896, enable_prefix_caching=True),
                   parallel_config=NS(tensor_parallel_size=4),
                   scheduler_config=NS(enable_chunked_prefill=True))

    def native(sched):
        split = sched._mamba_block_aligned_split
        counts = {"partial": split(p, 2688), "decode": split(d, 2),
                  "waiting": split(w, 5000, 16128, 0)}
        return NS(num_scheduled_tokens=counts)

    f = StringIO()
    out = run_step(s, native, f)
    check(out.num_scheduled_tokens == {"partial": 2688, "decode": 2, "waiting": 1792},
          "aggregate cap or decode preservation")
    check(json.loads(f.getvalue())["admitted"] == 1 and w.num_computed_tokens == 0,
          "APC offset drift")
    s.waiting = []
    check(run_step(s, native, f).num_scheduled_tokens["waiting"] == 4480, "inactive cap")
    s.waiting = [w]

    def exhausted(sched):
        split = sched._mamba_block_aligned_split
        counts = {"partial": split(p, MAX), "decode": split(d, 2),
                  "waiting": split(w, 2000, 16128, 0)}
        return NS(num_scheduled_tokens=counts)

    check(run_step(s, exhausted, StringIO()).num_scheduled_tokens ==
          {"partial": CAP, "decode": 2, "waiting": 0}, "exhausted cap")
    try:
        run_step(s, lambda x: 1 / 0, f)
    except ZeroDivisionError:
        pass
    check("_mamba_block_aligned_split" not in vars(s), "hook not restored")
    a = archived()["A1"]
    check(abs(a["net_required_s"] - 35.190462) < 1e-6 and a["context_s"] == 90.982,
          "A1 numbers")
    return "passed"


def activity(path):
    events = [json.loads(row) for row in path.read_text().splitlines()]
    check(all(under_pressure(e["prefills"], e["decodes"]) and
              0 <= e["used"] <= e["reserved"] <= CAP and
              0 <= e["admitted"] <= e["limited"] for e in events), "invalid trace")
    affected = sum(e["admitted"] for e in events)
    check(affected > 0, "no admitted clipped prefill, no credit")
    return {"pressure_steps": len(events), "admitted_clips": affected,
            "pressure_context_tokens": sum(e["used"] for e in events)}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    output = {"historical_diagnostic_only": archived()}
    if args.self_test:
        output["offline_checks"] = self_test()
    if args.trace:
        output["pressure_activity_only"] = activity(args.trace)
    print(json.dumps(output, indent=2))

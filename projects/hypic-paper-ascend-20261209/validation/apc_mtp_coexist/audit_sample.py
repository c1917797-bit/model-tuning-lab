"""Cross-check actual TP4 sample rows, MTP1 acceptances and all HTTP tokens."""
import json
from pathlib import Path
import sys
from q38_sample import digest
from analyze_schedule import read_arm, require


def read_trace(folder):
    ranks = [[json.loads(line) for line in (folder / f"sample-{i}.jsonl").read_bytes().splitlines()]
             for i in range(4)]
    require(len({len(r) for r in ranks}) == 1 and ranks[0], "incomplete TP4")
    for step, group in enumerate(zip(*ranks), 1):
        for i, record in enumerate(group):
            require(record["step"] == step and record["rank"] == i and record["rows"] == group[0]["rows"]
                    and (i == 0 or record["results"] is None), "sample layout not reproduced across TP")
        require(isinstance(group[0]["results"], list)
                and len(group[0]["results"]) == len(group[0]["rows"]), "missing sampler results")
    return ranks[0]


def validate(frames, cases, measured):
    cursor = {k: 0 for k in cases}
    packets = cursor.copy()
    passed = proposed = mixed = controlled = 0
    for frame in frames:
        rows, results = frame["rows"], frame["results"]
        require(len(rows) == len(results) and 0 < len(rows) <= 32 and
                len({row[0] for row in rows}) == len(rows), "sample shape")
        if any(row[0] in measured for row in rows):
            controlled += 1
            mixed += int(any(row[1] < 32768 for row in rows) and any(row[-1] for row in rows))
        for (k, start, length, drafts), (width, accepted, one, all_ids) in zip(rows, results):
            case = cases[k]
            pos = cursor[k]
            require(length > 0 and 0 <= start and drafts in (0, 1)
                    and (accepted is None if not drafts else type(accepted) is bool)
                    and width == 1 + int(bool(accepted)), "invalid acceptance")
            if start < 32768:
                require(pos == 0 and start+length <= 32768 and not drafts, "prefill")
                if start+length < 32768:
                    continue
            else:
                require(0 < pos < 512 and start == 32768+pos-1 and length == 1+drafts, "decode")
                if k in measured:
                    passed += int(bool(accepted))
                    proposed += drafts
            n = min(width, 512-pos)
            require(n == case["widths"][packets[k]] and
                    digest(case["ids"][pos:pos+n]) == (one if n == 1 else all_ids),
                    "sampler and SSE differ")
            cursor[k] += n
            packets[k] += 1
    require(all(cursor[k] == 512 and packets[k] == len(cases[k]["widths"]) for k in cases)
            and len(cases) == 34 and proposed and mixed, "coverage")
    return dict(measured_steps=controlled, mixed_speculative=mixed, drafts=proposed,
                accepted=passed, sampled_http_tokens=sum(cursor.values()), measured_tokens=32*512,
                schedule_equals_A_certified=False, formal_performance=False)


def audit(arm):
    _, observed, engine = read_arm(arm)
    keys = [f"warmup-{i:02}" for i in range(2)] + [f"request-{i:02}" for i in range(32)]
    prompts = [digest(json.loads((arm/"client"/key/"request.json").read_bytes())["prompt"]) for key in keys]
    report = validate(read_trace(arm/"q38_sample"), dict(zip(prompts, observed)), set(prompts[2:]))
    require(report["measured_steps"] == len(engine), "engine step count")
    return report


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True))

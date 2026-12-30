"""Audit one historical automatic HYPIC quality summary, using only two local Git blobs.

This is retrospective accounting. No request transcripts, ranks, caches or
timings are replayed. The two warmup requests are outside the scored panel.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "d2b6037277b54e53b6879a1257bd02e5f00fe376"
RECORD = ".agents/experiments/exp-20261218-hypic-auto-030.yaml"
REPORT = "projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_QUALITY_030.md"
PINS = {
    RECORD: "e0308bb68633e6a4ba38d2d80757e4a0b4f987821c7b194711c4656ae066d36b",
    REPORT: "1ecc35a40a3d6597dac90bd0567f6e6ab587359712c18289120114ee2182c3ce",
}


class HistoryUnavailable(ValueError):
    """No historical objects available in this local checkout."""


def _check(ok):
    if not ok:
        raise ValueError("inconsistent HYPIC quality archive")


def _blob(root, path):
    _check(path in PINS)
    result = subprocess.run(
        ["git", "--no-lazy-fetch", "--no-replace-objects", "cat-file", "blob", COMMIT + ":" + path],
        cwd=root,
        env=dict(
            os.environ,
            GIT_NO_LAZY_FETCH="1",
            GIT_ALLOW_PROTOCOL="",
            GIT_TERMINAL_PROMPT="0",
            GIT_OPTIONAL_LOCKS="0",
        ),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode:
        raise HistoryUnavailable(
            f"Missing local HYPIC history at {COMMIT} or unsupported offline Git. No fetch attempted."
        )
    _check(hashlib.sha256(result.stdout).hexdigest() == PINS[path])
    return result.stdout.decode("utf-8-sig")


def _numbers(pattern, text):
    matches = re.findall(pattern, text)
    _check(len(matches) == 1)
    return tuple(map(int, matches[0]))


def _same(source, **fields):
    _check(all(type(source[k]) is type(v) and source[k] == v for k, v in fields.items()))


def _scores(a, b, n):
    _check(0 < a <= n and 0 <= b <= n)
    return dict(
        n=n,
        correct_a=a,
        correct_b=b,
        loss_pp=100 * (a - b) / n,
        relative_loss_pct=100 * (a - b) / a,
    )


def _row(text, key, n):
    table = re.findall(r"^\| " + key + r" \| (.+?) \|$", text, re.M)
    _check(len(table) == 1)
    left, right, pp, relative, changes, truncated = (
        table[0].replace("**", "").replace("−", "-").split(" | ")
    )

    def parse(value):
        raw, pct = value.split("，")
        a, total = map(int, raw.split("/"))
        _check(total == n and pct == f"{100 * a / n:.2f}%")
        return a

    result = _scores(parse(left), parse(right), n)
    _check(pp == f"{result['loss_pp']:.2f}" and relative == f"{result['relative_loss_pct']:.2f}%")
    lost, gained = map(int, changes.split("/"))
    ta, tb = map(int, truncated.split("/"))
    a, b = result["correct_a"], result["correct_b"]
    _check(
        0 <= lost <= a
        and 0 <= gained <= n - a
        and a - lost + gained == b
        and 0 <= ta <= n
        and 0 <= tb <= n
    )
    return dict(result, lost=lost, gained=gained, truncated_a=ta, truncated_b=tb)


def _quality(text, matched):
    rounds = [_row(text, str(i), 127) for i in range(1, 4)]
    total = _row(text, "汇总", 381)
    for k in ("correct_a", "correct_b", "lost", "gained", "truncated_a", "truncated_b"):
        _check(sum(row[k] for row in rounds) == total[k])
    for arm in ("A", "B"):
        _same(
            matched[arm],
            correct=total["correct_" + arm.lower()],
            truncated=total["truncated_" + arm.lower()],
        )
    for k in ("loss_pp", "relative_loss_pct"):
        _check(math.isclose(matched[k], total[k], rel_tol=0, abs_tol=1e-12))
    options, finishes, ua, ub = _numbers(
        r"选项有 (\d+) 次变化，结束类型有 (\d+) 次变化，无法提取选项分别为 (\d+)、(\d+) 次", text
    )
    _same(matched, n=381, option_changes=options, finish_changes=finishes)
    _same(matched["A"], unparsed=ua)
    _same(matched["B"], unparsed=ub)
    _check(total["lost"] + total["gained"] <= options <= 381 and 0 <= finishes <= 381)
    subsets = {}
    for key, n in (("easy", 129), ("hard", 252)):
        a, b = _numbers(key + rf" 为 (\d+)/{n} → (\d+)/{n}", text)
        subsets[key] = _scores(a, b, n)
    for key in ("correct_a", "correct_b"):
        _check(sum(s[key] for s in subsets.values()) == total[key])
    _check(
        subsets["easy"]["relative_loss_pct"] > 1
        and f"{subsets['easy']['relative_loss_pct']:.2f}%" in text
    )
    return dict(
        **total,
        rounds=rounds,
        **subsets,
        option_changes=options,
        finish_changes=finishes,
        easy_relative_loss_over_one_percent=True,
    )


def _mixed(text, v, quality):
    row = v["natural"]
    routes = {}
    for name, label in (("native", "直接原生"), ("cold", "计算并保存状态"), ("hot", "实际恢复")):
        n, a, b = _numbers(r"\| " + label + r" \| (\d+) \| (\d+) \| (\d+) \|", text)
        _check(0 <= a <= n and 0 <= b <= n)
        routes[name] = dict(n=n, correct_a=a, correct_b=b)
    for field in ("n", "correct_a", "correct_b"):
        _check(sum(r[field] for r in routes.values()) == quality[field])
    hits, count, reused, tokens = _numbers(
        r"真实命中仅 (\d+)/(\d+)，复用 (\d+)/(\d+) 个输入 token", text
    )
    _same(
        row,
        n=count,
        prompt_tokens=tokens,
        reused_tokens=reused,
        **{k: r["n"] for k, r in routes.items()},
    )
    _check(
        count == 381
        and tokens == 2967281 * 3
        and hits == row["hot"] == 2
        and reused == hits * 16384
    )
    _check("后两轮零命中" in text and "每轮输入 2967281 token" in text and "两题试跑不计分" in text)
    writes = re.findall(
        r"含试跑的自然阶段每秩共发布 (\d+) 次，累计写入有效载荷约 ([0-9.]+) GiB，只恢复 (\d+) 次",
        text,
    )
    _check(len(writes) == 1)
    published, gib, restored = writes[0]
    _check(int(published) == row["cold"] + 2 and int(restored) == hits and float(gib) == 98.04)
    return (
        dict(
            row,
            routes=routes,
            request_hit_rate=hits / count,
            token_coverage=reused / tokens,
            hot_by_round=[hits, 0, 0],
        ),
        dict(
            warmup_requests_per_arm=2,
            publications_per_rank_including_warmup=int(published),
            cumulative_gib_per_rank_approx=float(gib),
            peak_gib=None,
        ),
    )


def _summary(doc, text):
    _same(doc, id="exp-20261218-hypic-auto-030", status="completed")
    v = doc["verification"]
    _same(v, report=REPORT, identical_challenge=0, full_paper_reproduced=False)
    _check(re.fullmatch("[a-f0-9]{64}", v["sha256"]) and v["sha256"] in text)
    _same(v["challenge"], n=8, hot=8, cold=0, native=0)
    _check("完整输出相同 0/8" in text)
    _check(
        all(
            s in text
            for s in (
                "Qwen3.8-27B BF16、TP4",
                "vLLM-Ascend 0.30.0",
                "两组均关闭原生 APC 和 MTP",
                "hypic-prefix 0.2.0.dev1",
                "LongBench v2 重建 127 题",
            )
        )
    )
    quality = _quality(text, v["matched"])
    natural, writes = _mixed(text, v, quality)
    return dict(
        schema="switch-hypic-history/v1",
        model="Qwen3.8-27B",
        evidence_sha256=v["sha256"],
        protocol=dict(
            soc="Ascend910B4",
            tp=4,
            dtype="BF16",
            vllm_ascend="0.30.0",
            plugin="hypic-prefix 0.2.0.dev1",
            apc=False,
            mtp=False,
            dataset="LongBench-v2 reconstruction",
            questions=127,
            repetitions=3,
        ),
        natural=natural,
        quality=quality,
        writes=writes,
        separate_forced_challenge=dict(n=8, exact_sequences=0),
        routes_posthoc=True,
        historical_summary_only=True,
        raw_traces_verified=False,
        item_level_verified=False,
        lossless_verified=False,
        performance_evidence=False,
        service_training=False,
        quality_accepted=False,
        query_rewrite_measured=False,
        deployment_permitted=False,
        device_requested=False,
    )


def audit(root=ROOT):
    """Read fixed blobs, never execute a script from the historical checkout."""
    doc = json.loads(_blob(root, RECORD))
    return dict(_summary(doc, _blob(root, REPORT)), commit=COMMIT, source_sha256=PINS.copy())


if __name__ == "__main__":
    try:
        json.dump(audit(), sys.stdout, sort_keys=True, allow_nan=False, indent=2)
        print()
    except HistoryUnavailable as exc:
        raise SystemExit(str(exc)) from None
    except (OSError, ValueError):
        raise SystemExit("Cannot verify pinned HYPIC summaries offline.") from None

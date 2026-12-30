"""Small labelled CPU probes. Only the private in-process suite contains text.

The callback returns text only. No finish reason, token count, truncation rate,
production canary or proof of service provenance can be inferred from it.
"""

import hashlib
import json
import os
from pathlib import Path

import switch_quality_pairs as pairs
import switch_rewrite_dataset as rewrite
import switch_rewrite_quality as quality
from switch_rewrite_export import _plain_file
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


ARMS = ("old_native", "new_native", "new_optimized")
REPEATS = 3
BENCHMARKS = ("gsm8k", "longbenchv2")
DEFAULT = (
    ("只写数字。二加三等于几？", "5", "arithmetic", False),
    ("Return only the digit in B7Q.", "7", "extraction", False),
    ("只复写引号中的字母“R”。", "R", "copy", True),
    ("Reply Y if 3 is odd, otherwise N.", "Y", "classification", True),
)


def _text(x):
    return type(x) is str and bool(x.strip())


def _chat(turns):
    valid = (
        type(turns) is list
        and turns
        and all(type(m) is dict and _text(m.get("content")) for m in turns)
    )
    require(valid, "invalid labelled conversation")
    offset = int(turns[0].get("role") == "system")
    require(
        (len(turns) - offset) % 2 == 1
        and all(
            m.get("role") == ("user", "assistant")[i % 2] for i, m in enumerate(turns[offset:])
        ),
        "expected a conversation ending at the user turn",
    )
    return (
        "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in turns)
        + "<|im_start|>assistant\n"
    )


def _prompt(text):
    require(_text(text), "missing quality prompt")
    if text.startswith("<|im_start|>"):
        require(text.rstrip().endswith("<|im_start|>assistant"), "incomplete ChatML prefix")
        return text
    return _chat([dict(role="user", content=text)])


def _custom(row, dataset):
    if dataset == "sft" and "messages" in row:
        messages = row["messages"]
        require(
            type(messages) is list
            and len(messages) >= 2
            and type(messages[-1]) is dict
            and messages[-1].get("role") == "assistant",
            "expected a final labelled assistant turn",
        )
        return _chat(messages[:-1]), messages[-1].get("content")
    if dataset == "sft" and "instruction" in row:
        task, context = row["instruction"], row.get("input", "")
        require(_text(task) and type(context) is str, "invalid SFT input")
        return _prompt(task + ("\n" + context if context else "")), row.get("output")
    return _prompt(row.get("question")), row.get("answer")


def _benchmark(row, dataset, scorer):
    require(_text(row.get("question")) and _text(row.get("answer")), "missing benchmark label")
    if dataset == "gsm8k":
        require(row["answer"].count("#### ") == 1, "invalid GSM8K reference")
        category = "all"
    else:
        require(
            row["answer"].strip() in ("A", "B", "C", "D")
            and all(
                _text(row.get(k))
                for k in ("context", "choice_A", "choice_B", "choice_C", "choice_D")
            ),
            "invalid LongBench-v2 choices or label",
        )
        category = digest([row.get("length"), row.get("difficulty")])
    prompt, answer = scorer["build_case"](dataset, row)
    if dataset == "gsm8k":
        require(answer.strip().lstrip("-").isdigit(), "invalid GSM8K answer")
    return _prompt(prompt), answer, category


def _read(path, dataset):
    p = Path(path)
    require(
        not str(path).replace("\\", "/").startswith("//")
        and "://" not in str(path)
        and (not p.drive or p.is_absolute()),
        "local quality dataset required",
    )
    p = Path(os.path.abspath(p))
    _plain_file(p)
    raw = p.read_bytes()
    pin = hashlib.sha256(raw).hexdigest()
    require(pin != rewrite.SHA256, "query_rewrite has no quality labels")
    text = raw.decode("utf-8-sig")
    if dataset == "longbenchv2":
        rows = json.loads(text, object_pairs_hook=rewrite._unique)
    else:
        rows = [json.loads(line, object_pairs_hook=rewrite._unique) for line in text.splitlines()]
    require(
        type(rows) is list and rows and all(type(r) is dict for r in rows), "invalid quality set"
    )
    return rows, pin


def suite(path=None, *, dataset="business", max_tokens=None):
    """Prepare a private labelled suite. Never serialize this intermediate value."""
    require(dataset in (*BENCHMARKS, "business", "sft"), "unsupported quality dataset")
    if path is None:
        require(dataset == "business", "supply the labelled local dataset")
        dataset = "functional"
        rows = [dict(question=q, answer=a, category=c, sensitive=s) for q, a, c, s in DEFAULT]
        pin = digest(rows)
    else:
        rows, pin = _read(path, dataset)
    cap = max_tokens if max_tokens is not None else (4 if dataset == "functional" else 1024)
    require(type(cap) is int and 1 <= cap <= 2048, "invalid quality token limit")
    scorer = quality._scorer() if dataset in BENCHMARKS else None
    result, ids, prompts = [], set(), set()
    for i, row in enumerate(rows):
        identifier = row.get("id", row.get("_id", i))
        require(
            type(identifier) in (str, int) and str(identifier).strip() and identifier not in ids,
            "missing or repeated quality ID",
        )
        ids.add(identifier)
        if scorer:
            prompt, answer, category = _benchmark(row, dataset, scorer)
            sensitive = False
        else:
            prompt, answer = _custom(row, dataset)
            category, sensitive = row.get("category", dataset), row.get("sensitive", True)
        require(
            _text(answer) and _text(category) and type(sensitive) is bool and prompt not in prompts,
            "missing quality label or duplicate prompt",
        )
        if dataset == "functional":
            # Only the built-in short controls request a direct answer. Include
            # the exact prefix in the manifest and preserve external prompts.
            prompt += "<think>\n\n</think>\n\n"
        prompts.add(prompt)
        result.append(
            dict(
                id=digest([pin, identifier]),
                dataset=dataset,
                source_sha256=pin,
                prompt=prompt,
                answer=answer.strip(),
                category_sha256=digest(category),
                sensitive=sensitive,
                max_tokens=cap,
            )
        )
    return result


def _manifest(rows):
    require(type(rows) is list and rows, "need a labelled suite")
    samples = []
    for row in rows:
        quality._fields(
            row, "id dataset source_sha256 prompt answer category_sha256 sensitive max_tokens"
        )
        require(
            _text(row["prompt"])
            and _text(row["answer"])
            and row["source_sha256"] != rewrite.SHA256
            and type(row["max_tokens"]) is int
            and 1 <= row["max_tokens"] <= 2048
            and type(row["sensitive"]) is bool
            and all(bound_sha(row[k]) for k in ("id", "source_sha256", "category_sha256")),
            "need independent labels and prompt identities",
        )
        samples.append(
            dict(
                id=row["id"],
                prompt_sha256=quality.text_pin(row["prompt"]),
                reference_sha256=quality.text_pin(row["answer"]),
                category_sha256=row["category_sha256"],
                sensitive=row["sensitive"],
            )
        )
    first = rows[0]
    require(
        first["dataset"] in (*BENCHMARKS, "functional", "business", "sft")
        and all(len({r[k] for r in rows}) == 1 for k in ("dataset", "source_sha256", "max_tokens"))
        and all(len({r[k] for r in samples}) == len(rows) for k in ("id", "prompt_sha256")),
        "mixed or duplicated quality suite",
    )
    return dict(
        dataset=first["dataset"],
        source_sha256=first["source_sha256"],
        samples=samples,
        max_tokens=first["max_tokens"],
        repetitions=REPEATS,
        scorer_sha256=quality.HYPIC
        if first["dataset"] in BENCHMARKS
        else script_id("switch_auto_quality.py"),
    )


def _score(rounds):
    correct = sum(row["correct"] for r in rounds for row in r)
    total = sum(map(len, rounds))
    return dict(
        correct=correct,
        total=total,
        accuracy=correct / total,
        stable=all(r == rounds[0] for r in rounds),
    )


def acquire(arm, suite, generate):
    """Invoke the caller's local model three times per prompt without passing labels."""
    require(arm in ARMS and callable(generate), "invalid CPU quality arm")
    manifest = _manifest(suite)
    dataset = manifest["dataset"]
    scorer = quality._scorer() if dataset in BENCHMARKS else None
    rounds = []
    for _ in range(REPEATS):
        run = []
        for item in suite:
            text = generate(item["prompt"], item["max_tokens"])
            require(type(text) is str, "generation must return text")
            if scorer:
                pred, correct = scorer["score_case"](dataset, text, item["answer"])
            else:
                pred = text.strip()
                correct = pred == item["answer"]
            run.append(
                dict(
                    id=item["id"],
                    response_sha256=quality.text_pin(text),
                    prediction_sha256=quality.text_pin(pred),
                    correct=correct,
                )
            )
        rounds.append(run)
    require(_manifest(suite) == manifest, "quality suite changed during acquisition")
    raw = dict(
        arm=arm,
        scope="cpu_diagnostic",
        manifest=manifest,
        suite_sha256=digest(manifest),
        rounds=rounds,
        score=_score(rounds),
    )
    return dict(raw, record_sha256=digest(raw))


def _validate(arm, report, manifest):
    quality._fields(report, "arm scope manifest suite_sha256 rounds score record_sha256")
    rounds = report["rounds"]
    require(
        report["arm"] == arm
        and report["scope"] == "cpu_diagnostic"
        and digest(report["manifest"]) == digest(manifest) == report["suite_sha256"]
        and report["record_sha256"]
        == digest({k: v for k, v in report.items() if k != "record_sha256"})
        and type(rounds) is list
        and len(rounds) == REPEATS,
        "different CPU quality contract or arm",
    )
    for run in rounds:
        require(
            type(run) is list and len(run) == len(manifest["samples"]) > 0, "missing quality row"
        )
        for sample, row in zip(manifest["samples"], run):
            quality._fields(row, "id response_sha256 prediction_sha256 correct")
            require(
                row["id"] == sample["id"]
                and type(row["correct"]) is bool
                and (
                    manifest["dataset"] == "gsm8k"
                    or row["correct"] == (row["prediction_sha256"] == sample["reference_sha256"])
                )
                and all(bound_sha(row[k]) for k in ("prediction_sha256", "response_sha256")),
                "invalid or reordered CPU result",
            )
    require(digest(_score(rounds)) == digest(report["score"]), "quality score drift")
    return rounds


def _pair(samples, baseline, candidate):
    # Only accuracy is observable. Do not feed a fictitious truncation flag
    # to the paired full-service evaluator.
    rows = []
    for i, sample in enumerate(samples):
        wins = losses = 0
        for left, right in zip(baseline, candidate):
            wins += right[i]["correct"] > left[i]["correct"]
            losses += right[i]["correct"] < left[i]["correct"]
        rows.append(
            dict(
                id=sample["id"],
                sensitive=sample["sensitive"],
                wins=wins,
                losses=losses,
                unchanged=REPEATS - wins - losses,
            )
        )

    def summary(indices):
        results = [pairs._paired(indices, a, b, "correct") for a, b in zip(baseline, candidate)]
        return pairs._aggregate(results, len(indices), "accuracy", 0)

    groups = {}
    for i, s in enumerate(samples):
        groups.setdefault(s["category_sha256"], []).append(i)
    return dict(
        overall=summary(range(len(samples))),
        categories={key: summary(indices) for key, indices in groups.items()},
        sensitive_losses=sum(row["losses"] for row in rows if row["sensitive"]),
        questions=rows,
    )


def compare(arms):
    """Compare the candidate to both controls without recording any generation text."""
    quality._fields(arms, " ".join(ARMS))
    manifest = arms[ARMS[0]]["manifest"]
    quality._fields(manifest, "dataset source_sha256 samples max_tokens repetitions scorer_sha256")
    samples, dataset = manifest["samples"], manifest["dataset"]
    require(
        dataset in (*BENCHMARKS, "functional", "business", "sft")
        and bound_sha(manifest["source_sha256"])
        and manifest["source_sha256"] != rewrite.SHA256
        and manifest["scorer_sha256"]
        == (quality.HYPIC if dataset in BENCHMARKS else script_id("switch_auto_quality.py"))
        and type(manifest["max_tokens"]) is int
        and 1 <= manifest["max_tokens"] <= 2048
        and manifest["repetitions"] == REPEATS
        and type(samples) is list
        and samples,
        "invalid quality suite or scorer",
    )
    for row in samples:
        quality._fields(row, "id prompt_sha256 reference_sha256 category_sha256 sensitive")
        require(
            type(row["sensitive"]) is bool
            and row["reference_sha256"] != quality.text_pin("")
            and all(
                bound_sha(row[k])
                for k in ("id", "prompt_sha256", "reference_sha256", "category_sha256")
            ),
            "invalid quality row pin",
        )
    require(
        all(len({s[k] for s in samples}) == len(samples) for k in ("id", "prompt_sha256")),
        "repeated quality question",
    )
    if dataset == "functional":
        require(
            digest(_manifest(suite(max_tokens=manifest["max_tokens"]))) == digest(manifest),
            "changed default CPU quality suite",
        )
    runs = {a: _validate(a, arms[a], manifest) for a in ARMS}
    scores = {a: _score(runs[a]) for a in ARMS}
    reasons = [a + ".unstable" for a in ARMS if not scores[a]["stable"]]
    candidate = scores["new_optimized"]
    if not candidate["correct"]:
        reasons.append("no_correct_target_answer")
    elif dataset == "functional" and candidate["correct"] != candidate["total"]:
        reasons.append("functional_incorrect")
    if runs["new_native"] != runs["new_optimized"]:
        reasons.append("optimized_output_drift")
    comparisons = {}
    for i, left in enumerate(ARMS):
        for right in ARMS[i + 1 :]:
            key = left + "_to_" + right
            pair = _pair(manifest["samples"], runs[left], runs[right])
            comparisons[key] = pair
            if right == "new_optimized":
                if pair["sensitive_losses"]:
                    reasons.append(key + ".sensitive_loss")
                if any(
                    c["verdict"] != "within_limits"
                    for c in (pair["overall"], *pair["categories"].values())
                ):
                    reasons.append(key + ".accuracy_loss")
    return dict(
        scope="cpu_diagnostic",
        suite_sha256=digest(manifest),
        repetitions=REPEATS,
        questions=len(manifest["samples"]),
        passed=not reasons,
        veto=bool(reasons),
        reasons=reasons,
        scores=scores,
        pairs=comparisons,
        truncation_checked=False,
        deployment_permitted=False,
        quality_evidence=False,
        service_evidence=False,
    )

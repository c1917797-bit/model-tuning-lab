"""Short, fixed-length greedy probes on two caller-owned CPU models.

The clock starts after input encoding, includes forward, cache handling and
greedy selection, and stops on token four. No tokenizer, download, service,
placement change or actual business workload is involved. Review needs no torch.
"""

from itertools import permutations
import time

from switch_pair_risk import compare
from switch_trial import digest, require
from switch_tuning import bound_sha


SCHEMA = "switch-pair-timing/v1"
ARMS = ("old_native", "new_native", "new_last")
ORDERS = (ARMS, *permutations(ARMS))  # One warmup, then every order exactly once.
TOKENS = 4
CPU = "2.8.0+cpu"


def _nat(n):
    return type(n) is int and 0 < n < 2**63


def _fields(row, keys):
    require(type(row) is dict and row.keys() == set(keys.split()), "invalid CPU timing fields")


def _prompt_ids(prompts, models):
    require(type(prompts) is list and len(prompts) >= 2, "need independent short prompts")
    vocab = min(m["vocab_size"] for m in models.values())
    context = min(m["max_position_embeddings"] for m in models.values())
    result = []
    for ids in prompts:
        require(
            type(ids) is list
            and 1 <= len(ids) <= 512
            and len(ids) + TOKENS <= context
            and all(type(t) is int and 0 <= t < vocab for t in ids),
            "invalid short CPU input",
        )
        result.append(digest(ids))
    require(len(set(result)) == len(result), "repeated prompt")
    return result


def _identity(model):
    import torch
    from switch_state_capture import weights

    cfg = model.config
    require(
        cfg.model_type in ("qwen3", "qwen3_next")
        and cfg._attn_implementation == "eager"
        and not getattr(model, "hf_device_map", None)
        and all(not m.training and not hasattr(m, "_hf_hook") for m in model.modules())
        and all(
            t.device.type == "cpu" and (not t.is_floating_point() or t.dtype == torch.float32)
            for t in (*model.parameters(), *model.buffers())
        ),
        "need local eager FP32 CPU models in eval mode",
    )
    return dict(
        weights_sha256=weights(model),
        model_type=cfg.model_type,
        vocab_size=cfg.vocab_size,
        max_position_embeddings=cfg.max_position_embeddings,
    )


def _metrics(stamps):
    require(
        type(stamps) is list
        and len(stamps) == TOKENS + 1
        and all(type(t) is int and 0 <= t < 2**63 for t in stamps)
        and all(a < b for a, b in zip(stamps, stamps[1:])),
        "invalid greedy token clocks",
    )
    first, *decode = [b - a for a, b in zip(stamps, stamps[1:])]
    return dict(
        ttft_ns=first,
        decode_steps_ns=decode,
        throughput_tps=TOKENS * 1e9 / (stamps[-1] - stamps[0]),
    )


def _run(model, arm, prompt, pin, clock):
    import torch

    keep = int(arm == "new_last")
    ids = torch.tensor([prompt], dtype=torch.long, device="cpu")
    cache = None
    answer, logits, lengths = [], [], []
    stamps = [clock()]
    for i in range(TOKENS):
        if i:
            ids = torch.tensor([[answer[-1]]], dtype=torch.long, device="cpu")
        out = model(input_ids=ids, use_cache=True, past_key_values=cache, logits_to_keep=keep)
        cache = out.past_key_values
        require(cache is not None, "missing CPU KV cache")
        token = out.logits[0, -1].argmax().item()
        stamps.append(clock())
        answer.append(token)
        logits.append(out.logits)
        lengths.append(cache.get_seq_length())
    # Check all logits after timing, so validating unused native rows does
    # not give the last-row candidate an artificial time advantage.
    for i, values in enumerate(logits):
        require(
            lengths[i] == len(prompt) + i
            and values.device.type == "cpu"
            and values.dtype == torch.float32
            and tuple(values.shape) == (1, 1 if keep or i else len(prompt), model.config.vocab_size)
            and torch.isfinite(values).all().item(),
            "wrong CPU cache growth, logits width or numerical result",
        )
    return dict(
        arm=arm,
        prompt_sha256=pin,
        answer_sha256=digest(answer),
        logits_to_keep=keep,
        logits_rows=[t.shape[1] for t in logits],
        stamps_ns=stamps,
        **_metrics(stamps),
    )


def measure(old, new, prompts, *, clock=time.perf_counter_ns):
    """Measure without mutating either supplied model or changing global thread settings."""
    import torch

    require(
        old is not new
        and torch.__version__ == CPU
        and torch.get_num_threads() == 1
        and not torch.is_autocast_enabled("cpu"),
        "expected independent single-thread torch CPU models",
    )
    models = dict(old=_identity(old), new=_identity(new))
    pins = _prompt_ids(prompts, models)
    samples = []
    with torch.inference_mode(), torch.device("cpu"):
        for ids, pin in zip(prompts, pins):
            rounds = [
                [_run(old if a == "old_native" else new, a, ids, pin, clock) for a in order]
                for order in ORDERS
            ]
            samples.append(dict(prompt_sha256=pin, input_tokens=len(ids), rounds=rounds))
    require(models == dict(old=_identity(old), new=_identity(new)), "CPU model changed during run")
    raw = dict(schema=SCHEMA, torch=CPU, threads=1, models=models, prompts=samples)
    _validate(raw)
    return raw


def _validate(raw):
    _fields(raw, "schema torch threads models prompts")
    require(
        raw["schema"] == SCHEMA
        and raw["torch"] == CPU
        and type(raw["threads"]) is int
        and raw["threads"] == 1,
        "changed CPU protocol",
    )
    _fields(raw["models"], "old new")
    for model in raw["models"].values():
        _fields(model, "model_type weights_sha256 vocab_size max_position_embeddings")
        require(
            model["model_type"] in ("qwen3", "qwen3_next")
            and bound_sha(model["weights_sha256"])
            and _nat(model["vocab_size"])
            and _nat(model["max_position_embeddings"]),
            "invalid CPU model identity",
        )
    context = min(m["max_position_embeddings"] for m in raw["models"].values())
    prompts = raw["prompts"]
    require(type(prompts) is list and len(prompts) >= 2, "incomplete prompt set")
    seen = set()
    end = 0
    for sample in prompts:
        _fields(sample, "prompt_sha256 input_tokens rounds")
        pin, length, rounds = sample["prompt_sha256"], sample["input_tokens"], sample["rounds"]
        require(
            bound_sha(pin)
            and pin not in seen
            and _nat(length)
            and length <= 512
            and length + TOKENS <= context
            and type(rounds) is list
            and len(rounds) == len(ORDERS),
            "invalid prompt or incomplete rounds",
        )
        seen.add(pin)
        for rows, order in zip(rounds, ORDERS):
            require(type(rows) is list and len(rows) == len(ARMS), "missing paired arm")
            for row, arm in zip(rows, order):
                _fields(
                    row,
                    "arm prompt_sha256 answer_sha256 logits_to_keep logits_rows stamps_ns ttft_ns decode_steps_ns throughput_tps",
                )
                keep = int(arm == "new_last")
                stamps = row["stamps_ns"]
                expected = _metrics(stamps)
                require(
                    row["arm"] == arm
                    and row["prompt_sha256"] == pin
                    and bound_sha(row["answer_sha256"])
                    and type(row["logits_to_keep"]) is int
                    and row["logits_to_keep"] == keep
                    and type(row["logits_rows"]) is list
                    and all(map(_nat, row["logits_rows"]))
                    and row["logits_rows"] == [1 if keep else length, 1, 1, 1]
                    and end <= stamps[0]
                    and digest(expected) == digest({k: row[k] for k in expected}),
                    "wrong arm, input, overlapping clocks, logits rows or metrics",
                )
                end = stamps[-1]


def verify_bindings(raw, prompts, weights, answers):
    """Independently supplied prompt tokens, weight pins and ordered four-token digests."""
    _validate(raw)
    _fields(weights, "old new")
    require(
        all(map(bound_sha, weights.values())) and type(answers) is list, "invalid reference pins"
    )
    for expected in answers:
        _fields(expected, " ".join(ARMS))
        require(all(map(bound_sha, expected.values())), "invalid answer pins")
    pins = _prompt_ids(prompts, raw["models"])
    return (
        len(prompts) == len(raw["prompts"]) == len(answers)
        and all(weights[k] == m["weights_sha256"] for k, m in raw["models"].items())
        and all(
            pin == sample["prompt_sha256"]
            and len(ids) == sample["input_tokens"]
            and all(
                row["answer_sha256"] == answer[row["arm"]]
                for rows in sample["rounds"]
                for row in rows
            )
            for ids, pin, sample, answer in zip(prompts, pins, raw["prompts"], answers)
        )
    )


def _arm(rows):
    elapsed = sum(row["stamps_ns"][-1] - row["stamps_ns"][0] for row in rows)
    first = sum(row["ttft_ns"] for row in rows)
    n = len(rows)
    return dict(
        requests=n,
        elapsed_ns=elapsed,
        mean_ttft_ms=first / (n * 1e6),
        mean_tpot_ms=(elapsed - first) / (n * (TOKENS - 1) * 1e6),
        throughput_tps=n * TOKENS * 1e9 / elapsed,
    )


def _panel(data):
    def pairs(arm):
        # Pool work and time by crossed order across inputs. Never average rates
        # or treat a long input as a different repeat of a short one.
        rows = data[arm]
        repeats = len(ORDERS) - 1
        groups = [rows[i::repeats] for i in range(repeats)]
        return dict(
            throughput=[
                (len(g) * TOKENS, sum(r["stamps_ns"][-1] - r["stamps_ns"][0] for r in g))
                for g in groups
            ],
            ttft=[(len(g), sum(r["ttft_ns"] for r in g)) for g in groups],
            tpot=[
                (len(g) * (TOKENS - 1), sum(sum(r["decode_steps_ns"]) for r in g)) for g in groups
            ],
        )

    rates = {arm: pairs(arm) for arm in ARMS}
    return {
        f"{left}_to_{right}": {
            key: compare(rates[left][key], rates[right][key])[0] for key in rates[left]
        }
        for left, right in zip(ARMS, ARMS[1:])
    }


def review(measurements):
    """Recompute all metrics. A latency tie, ambiguity or output drift retains native."""
    _validate(measurements)
    reasons, holds, panels = set(), set(), []
    all_rows = {a: [] for a in ARMS}
    for sample in measurements["prompts"]:
        data = {a: [] for a in ARMS}
        answers = {a: set() for a in ARMS}
        for j, rows in enumerate(sample["rounds"]):
            for row in rows:
                arm = row["arm"]
                answers[arm].add(row["answer_sha256"])
                if j:
                    data[arm].append(row)
                    all_rows[arm].append(row)
        for arm, observed in answers.items():
            if len(observed) != 1:
                reasons.add(f"unstable_{arm}")
        if answers["new_native"] != answers["new_last"]:
            reasons.add("new_tokens_differ")
        panel = _panel(data)
        # All six runs count. Demand a consistent first-token and total
        # benefit on each input, plus no pooled decode regression.
        pair = panel["new_native_to_new_last"]
        for k in ("ttft", "throughput"):
            if min(pair[k]["pooled_ratio"], *pair[k]["leave_one_out"]) <= 1 or pair[k]["losses"]:
                holds.add(f"no_consistent_{k}_benefit")
        if not pair["tpot"]["relative_pass"]:
            holds.add("decode_regression")
        panels.append(
            dict(
                prompt_sha256=sample["prompt_sha256"],
                comparisons=panel,
                arms={a: _arm(data[a]) for a in ARMS},
            )
        )
    return dict(
        selected="new_native" if reasons or holds else "new_last",
        passed=not reasons,
        reasons=sorted(reasons),
        selection_reasons=sorted(holds),
        arms={a: _arm(all_rows[a]) for a in ARMS},
        comparisons=_panel(all_rows),
        prompts=panels,
        scope="cpu_diagnostic",
        warmups=1,
        repeats=len(ORDERS) - 1,
        output_tokens=TOKENS,
        measurements_sha256=digest(measurements),
        performance_evidence=False,
        service_training=False,
        deployment_permitted=False,
        quality_evidence=False,
        old_best=False,
        device_requested=False,
    )

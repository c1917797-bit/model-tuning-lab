---
name: ascend-model-quality-evaluation
description: Use for Ascend accuracy and model-quality decisions. Freeze paired thinking modes and output caps, measure baseline variability and separate quality from performance.
---

# Ascend Model Quality Evaluation

## Purpose

Produce a reproducible quality decision for an Ascend inference change. This
skill owns dataset accuracy, semantic quality, deterministic canaries, and
quality-regression claims. Use `ascend-benchmark-evidence` separately for
latency, throughput, and resource claims.

## Default Paper-to-Ascend quality ruler

Unless the owning experiment freezes a stricter dataset-specific contract, use:

- baseline and candidate evaluated on the same dataset files, sample IDs,
  order, prompts, chat template, tokenizer, postprocessor, and scorer;
- default with thinking disabled, `enable_thinking=false`, `max_output_tokens=1024`
- with thinking enabled, `enable_thinking=true`, `max_output_tokens=2048`
- natural stopping with `ignore_eos=false`. The cap covers reasoning and final
  answer together. Keep the actual output length and finish reason.
- `seed=0` and `temperature=0`
- concurrency 32 and three complete repetitions per arm and dataset;
- a fresh service lifecycle for quality after performance measurement;
- LongBench-v2 and GSM8K when reproducing the current HYPIC ruler; include
  NIAH+ or CEval only when their authoritative frozen files and scorers exist.

Freeze one profile for both arms. Verify the effective chat template,
request and service settings. If the requested mode cannot be established,
record the limitation and withhold a mode-specific verdict.

Use the [baseline reuse check](../ascend-benchmark-evidence/SKILL.md#baseline-reuse)
before scheduling a run. Include the evaluator, scorer, postprocessing,
mode, cap, stopping behavior and per-sample evidence in the comparison.
Preserve the historical HYPIC 1024-token run and the r19 non-thinking
2048-token run under their original contracts and decisions. Never pool them.

## Protocol

1. Establish an environment fingerprint with
   `ascend-npu-environment-orientation`.
2. Declare the baseline denominator, candidate switch, datasets, scorer,
   quality metrics, failure thresholds, and allowed decision scope before the
   candidate run.
3. Freeze dataset bytes and hashes, sample IDs and order, prompt/chat template,
   tokenizer revision, preprocessing, answer extraction, postprocessing,
   request concurrency, generation settings, timeout/retry policy, and
   evaluator revision.
4. Run a deterministic short canary before the full suite. For outputs of at
   most 512 tokens where deterministic execution is expected, require zero
   within-arm variance and exact baseline/candidate token equality.
5. Verify three matching baseline runs or measure them if missing or invalid.
   Record per-sample results, aggregate score, run-to-run range, failures,
   timeouts, retries, finish reasons, and length-limit rate.
6. Stop the service used for performance or baseline work. Start the exact
   frozen candidate configuration, prove the intended treatment is active, and
   run the same quality suite three times.
7. Compare paired samples as well as aggregate scores. Report each run, mean,
   standard deviation or confidence interval when supported, absolute
   percentage-point delta, baseline repeat range, and per-category regressions.
8. Classify the quality result as `pass`, `regression`, `inconclusive`,
   or `invalid`. Preserve negative and incomplete results.

## Decision gates

A quality pass requires all applicable conditions:

- every required sample has a traceable result and the raw/detail hashes match
  the summary;
- baseline and candidate contracts match except for the declared treatment;
- no material dataset, category, long-context, or length-limit cliff is hidden
  by the aggregate mean;
- the candidate delta is within the predeclared tolerance informed by measured
  baseline variability;
- deterministic canaries satisfy their exact-match requirement;
- treatment activation and physical Ascend execution are proven.

If a required dataset is missing, the service changes identity during the run,
the selected mode or cap is not actually applied, or artifacts disagree, fail closed
as `invalid` or `inconclusive`; do not substitute another dataset silently.

## Evidence and claims

Store concise contracts and summaries in Git. Keep datasets, raw responses,
weights, and large traces outside Git, recording paths, hashes, retention, and
the source commit.

Allowed wording is scoped, for example: “no material quality regression was
observed on this frozen suite within measured baseline variability.”

Do not claim universal losslessness, mathematical equivalence, or quality
preservation across models, hardware, topology, traffic, or output caps.

For the reusable contract and report fields, read
[quality-test-contract.md](references/quality-test-contract.md).

## Reviewed practice

- r19 LongBench 保留质量拒绝，速度提升不能改判。 (`oct-r19-longbench`)
- GSM8K 单项结果不能代替完整质量协议。 (`oct-r19-gsm8k-alone`)
- v2p2 普通 C16 与显式热路径分别计分，禁止跨场景抵消失败。 (`dec-v2p2-c16`)

See [review ledger](../../lesson-review.json) for source fingerprints and scope. Check current status before reuse.

## Historical decisions

- 样本 ID 恒定时检查联合键唯一性、参考答案与样本覆盖。按调度方式和缓存命中分组，禁止用热路径净增抵消普通并发失败。 (`device-evidence-20261219`)

See [review history](../../lesson-review.json) for linked evidence and limits.

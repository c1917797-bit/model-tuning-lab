# Quality test contract

For model switches, keep the 357 unlabelled rows in [query_rewrite](../../../../benchmarks/query_rewrite/README.md)
for fixed-batch performance. Use separate labelled sets for quality. Before
deferring a plan on quality grounds, [freeze both arms and rescore raw responses](../../../../docs/SWITCH_REWRITE_QUALITY.md).
Review [paired changes and baseline variation](../../../../docs/SWITCH_QUALITY_PAIRS.md)
for the full set and each critical category. A tie can hide a regression.
Only [previously reviewed failures](../../../../docs/SWITCH_REWRITE_CUTOFF.md)
can affect a dated offline replay. These checks cannot grant production approval.

Use this reference when creating or reviewing a concrete quality experiment.

## Required identity

- experiment ID and Git commit;
- baseline and candidate model/checkpoint/tokenizer identities;
- container image digest, framework/CANN/driver identity, TP/DP, physical NPU
  IDs, CPU binding, and service configuration hash;
- the single treatment switch and runtime activation evidence.

## Frozen input and evaluator

- dataset names, revisions, absolute external paths, SHA256 hashes, sample IDs,
  order, and expected sample counts;
- prompt and chat template, few-shot policy, preprocessing, answer extraction,
  postprocessor, scorer name/version, and evaluator source commit;
- retry, timeout, failed-sample, duplicate-sample, and resume semantics.

## Frozen generation profile

Use the first profile by default. Select exactly one complete profile for
both arms before scoring. The second profile shares one budget across
thinking and answer tokens. Preserve natural EOS in either mode.

### Thinking disabled

```json
{
  "max_output_tokens": 1024,
  "ignore_eos": false,
  "seed": 0,
  "temperature": 0,
  "enable_thinking": false,
  "concurrency": 32,
  "repetitions_per_arm_and_dataset": 3
}
```

### Thinking enabled

```json
{
  "max_output_tokens": 2048,
  "ignore_eos": false,
  "seed": 0,
  "temperature": 0,
  "enable_thinking": true,
  "concurrency": 32,
  "repetitions_per_arm_and_dataset": 3
}
```

Record additional sampling and stopping parameters and verify their effective
values. A changed field invalidates comparison with the previous profile.
Use only baseline runs that match the selected profile and environment.

## Per-run evidence

For every arm, dataset, and repetition record:

- expected, attempted, successful, failed, timed-out, retried, and scored
  sample counts;
- correct count and dataset score;
- per-sample ID, prediction hash, extracted answer, score/pass state, finish
  reason, input/output token counts, and error state;
- stop-versus-length finish-reason counts and the length-limit rate;
- raw/detail artifact path and SHA256;
- service instance ID, service configuration hash, and treatment activation
  evidence.

## Aggregate comparison

Report each run and:

- baseline and candidate mean;
- run-to-run range and standard deviation;
- absolute percentage-point delta;
- paired per-sample wins, losses, and unchanged count when meaningful;
- per-category/task deltas;
- confidence interval or paired bootstrap when the scorer supports it;
- deterministic-canary equality and within-arm variance.

Do not use an arbitrary universal “one percentage point is noise” rule.
Interpret the predeclared tolerance together with the measured baseline
variability, paired samples, dataset size, and critical-category gates.

## Lifecycle

Keep performance and quality services separate. When reusing an audited
baseline, link its three repetitions and release proof and skip steps 2–3.
Otherwise complete all five steps.

1. finish performance and stop that service;
2. start the frozen quality baseline, wait for health, record identity, warm up
   if the contract requires it, and run three quality repetitions;
3. stop the baseline;
4. start the one-switch candidate, verify the matching invariant hash and
   treatment activation, and run three repetitions;
5. stop the candidate and prove owned resources were released.

Do not reuse profiler, compilation-capture, RRQR-capture, or diagnostic state
as ordinary quality evidence unless the contract explicitly includes and
matches that state in both arms.

## Final classification

- `pass`: all evidence and thresholds pass for the frozen scope.
- `regression`: a predeclared quality or critical-category gate fails.
- `inconclusive`: evidence is complete enough to inspect but cannot support a
  decision because uncertainty or variability is too large.
- `invalid`: contract drift, missing samples, identity mismatch, artifact
  disagreement, or execution-proof failure invalidates the comparison.

Preserve the exact scope, exclusions, recovery state, allowed claims, forbidden
claims, raw artifact hashes, and next gate.

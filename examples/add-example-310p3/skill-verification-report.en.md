# Optimizing `add_example` on Ascend 310P3 with per-round profiling

2026-12-17 · Official CannBot workflow harness · `kernel-target-driven-rsi` · Codex

**Candidate 3 passed official verification with a score of 79.7458, below the target of 85.** Mean latency fell from **53.648 µs** for the baseline to **47.119 µs** for the selected version, a **12.17% reduction**. These means include all valid reports for each version and give equal weight to all five input sizes. Measurements varied across runs, and the number of retests was limited. The results apply only to the inputs and timing interval described below.

## 1. Runtime environment and profiling setup

### Hardware, source code, and workflow

- The experiment ran on Ascend 310P3 device 0 with CANN 9.2.0 in the experiment container. The experiment directory was `$RUN`. The run used commit `ba2de6e5e30f4512d970974feb4aac7db410c878` on the `master` branch of the [official CannBot repository](https://gitcode.com/cann/cannbot). A check confirmed that all tracked files were unchanged.
- The operator came from [ops-transformer](https://gitcode.com/cann/ops-transformer) at commit `8fc72845036185b5b24fc6769a7e87c924301421`. The original baseline source was in `$SOURCE`. The build retained the host-side `ascend310p` registration and used `bash build.sh --pkg --soc=ascend310p --ops=add_example` to build and install the operator.
- The project linked to the official `kernel-target-driven-rsi` skill. The official `run_workflow.py` script invoked `workflow-orchestrator` to run `kernel-target-driven-rsi.yaml`. Separate SSH channels handled orchestration and the workflow's internal roles. The local Codex CLI 0.178.0-alpha.5 used `gpt-6.3-astra` for execution, exploration, implementation, and independent verification. The device-side workflow did not install, invoke, or depend on the maintainer's skill.

### Profiling changes and checks

- A [standalone adapter](inputs/profile_adapter.py) and a [profiling runner](inputs/profile_runner.cpp) handled data collection outside the official plugin. The separate campaign configuration was sealed again. The hashes of the existing [scoring program](inputs/evaluate_add.py) and [ACLNN runner](inputs/runner_add_example.cpp) remained unchanged.
- An initial profiling test on the previously installed version yielded 13 task records for 65536 elements. A subsequent batch test across all five sizes yielded 115 records. The analysis excluded 3 warm-up runs per size. These tests verified profiling support and provided a reference for the previous version. They did not contribute to any score in this report.
- After each successful official evaluation, a separate process ran `msprof --task-time=on --aic-mode=task-based --aic-metrics=PipeUtilization` on the same installed version. The workflow checked the hashes of the official report and device files before and after profiling. Each profiling run covered all five sizes and checked the device, tensor shapes, outputs against the CPU reference, chronological order, and record count for each size. Scoring and profiling used separate runs.

## 2. Operator, test cases, and scoring targets

`aclnnAddExample` adds two FP32 tensors of identical shape `[N,1,1,1]` element by element. The test used the fixed random seed 20261216. For each size, the runner performed 3 warm-up calls and then used `aclrtEvent` to time 20 calls to the second stage of the ACLNN API. The reported latency is the arithmetic mean of those 20 measurements. Workspace queries and allocations took place outside the timed interval.

Every element of the final output matched the CPU reference numerically. The tests did not cover unaligned tail blocks, INT32 inputs, special floating-point values, or end-to-end model performance.

| N | Original measured latency (`baseline_us`) | Target latency (`target_us`) |
| ---: | ---: | ---: |
| 1024 | 72.553 | 25.39355 |
| 4096 | 85.462 | 29.91170 |
| 16384 | 81.672 | 28.58520 |
| 65536 | 84.840 | 29.69400 |
| 1048576 | 82.156 | 28.75460 |

The [sealed configuration](inputs/campaign.json) set `max_candidates=11`, `max_cycles=10`, and `target_score=85`. For each size, the target latency T remained at 35% of the original measured latency. The official scoring anchor B was 70% of that same original measurement. E denotes the latency from an official evaluation with profiling disabled.

For runs that passed all cases and recorded positive latencies, the workflow calculated the score across all five sizes as follows.

`50 + 50 × mean((B−T)/(E+B−2T))`

## 3. Optimization and verification results

The workflow took approximately 42 minutes, including compilation, deployment, official measurements, separate profiling runs, and verification. This excludes the preliminary profiling tests.

The workflow used all 10 evaluations, covering 1 initial baseline measurement, 5 new candidates, and 4 comparative retests. Candidate 1 failed to link. The remaining evaluations produced **9 valid score reports, 45 per-case correctness checks, and 9 corresponding hardware profiling runs**. These runs yielded 1035 profiling task records, of which 900 contributed to the medians.

### Candidate decisions

| Candidate | Profiling evidence and change | Initial score / retest | Outcome |
| --- | --- | ---: | --- |
| 1 | High scalar execution time for small tensors prompted a single-block addition attempt. The header-defined variable template `IS_FP32<float>` had multiple definitions. | No score | Linking failed. The next implementation received the error details. No latency was recorded. |
| 2 | Merging the input queues reduced median scalar time for 1024 elements from 6.6705 to 4.7065 µs. | 78.9137 / 75.8712 | Rejected. Conservative score gain of −2.1581 points. |
| 3 | Based on candidate 2's results, this version retained 8 cores and double buffering. The only change was to reduce the loop count for short blocks from 16 to 2. | 80.9464 / 79.7458 | Selected. Conservative score gain of +2.6591 points. |
| 4 | Vector and scalar activity at 1048576 elements prompted a test with an explicit vector repeat count. | 79.3416 | Did not outperform its parent. |
| 5 | High MTE2 activity at larger sizes prompted an attempt to prefetch the next block. | 78.2832 | Did not outperform its parent. |

### Official event-measured latency

The table lists valid reports in the order the workflow produced them. All latency columns are in µs. Every report passed all 5 correctness checks. The linking failure after the initial baseline measurement appears in the candidate table above.

| Report | Version | 1024 | 4096 | 16384 | 65536 | 1048576 | Score | Cases passed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Baseline | 46.495 | 51.180 | 50.225 | 50.438 | 55.892 | 78.0293 | 5/5 |
| 2 | Candidate 2 | 46.023 | 49.658 | 48.918 | 49.993 | 51.444 | 78.9137 | 5/5 |
| 3 | Baseline, retest 1 | 69.384 | 48.492 | 54.470 | 54.422 | 60.667 | 75.2721 | 5/5 |
| 4 | Candidate 2, retest 1 | 63.958 | 52.111 | 53.930 | 57.565 | 50.428 | 75.8712 | 5/5 |
| 5 | Candidate 3 | 40.165 | 43.607 | 50.129 | 45.499 | 51.940 | 80.9464 | 5/5 |
| 6 | Baseline, retest 2 | 47.120 | 54.520 | 49.897 | 56.075 | 55.437 | 77.0866 | 5/5 |
| 7 | Candidate 3, retest 1 | 46.242 | 46.861 | 47.693 | 45.930 | 53.125 | 79.7458 | 5/5 |
| 8 | Candidate 4 | 45.389 | 42.542 | 47.453 | 49.771 | 60.846 | 79.3416 | 5/5 |
| 9 | Candidate 5 | 41.829 | 45.836 | 50.789 | 52.667 | 65.052 | 78.2832 | 5/5 |

The retest rule required the candidate's lowest score to exceed its parent's highest score by strictly more than 0.05 points. For candidate 3, the workflow used the second and third baseline measurements. The conservative score gain was `79.74578631747846 − 77.08664167498257 = 2.65914464249589` points. Official verification used this comparison set. The descriptive statistics below include all baseline measurements.

### Selected version versus baseline

All latencies are in µs. The original measurement is the reference used to derive the scoring anchor and target. The initial baseline is the first baseline report from this campaign. The official result is the second report for candidate 3. The mean columns cover all 3 baseline runs and both runs of candidate 3. Negative percentages indicate lower latency.

| N | Original measurement | Initial baseline | Candidate 3 official | Change vs. initial baseline | Baseline mean | Candidate 3 mean | Change in mean |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 72.553 | 46.495 | 46.242 | -0.54% | 54.333 | 43.204 | -20.48% |
| 4096 | 85.462 | 51.180 | 46.861 | -8.44% | 51.397 | 45.234 | -11.99% |
| 16384 | 81.672 | 50.225 | 47.693 | -5.04% | 51.531 | 48.911 | -5.08% |
| 65536 | 84.840 | 50.438 | 45.930 | -8.94% | 53.645 | 45.715 | -14.78% |
| 1048576 | 82.156 | 55.892 | 53.125 | -4.95% | 57.332 | 52.533 | -8.37% |
| Five-size mean | 81.337 | 50.846 | 47.970 | -5.66% | 53.648 | 47.119 | -12.17% |

### How msprof data informed the next round

The table compares medians from the last profiling run for each version. Several pipelines can be active at the same time, so their activity percentages cannot be added together. The percentages alone cannot establish whether a pipeline stalled.

| N | Baseline task (µs) | Candidate 3 task (µs) | Baseline scalar (µs) | Candidate 3 scalar (µs) | Candidate 3 MTE2 activity |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 8.281 | 2.5 | 6.6745 | 1.301 | 25.25% |
| 4096 | 8.281 | 2.474 | 6.674 | 1.3025 | 27.00% |
| 16384 | 8.281 | 2.5 | 6.6735 | 1.3 | 30.55% |
| 65536 | 8.281 | 5.156 | 6.6745 | 1.302 | 65.05% |
| 1048576 | 11.771 | 11.914 | 6.6745 | 6.6755 | 86.35% |

All 5 exploration steps and all 5 implementation steps received the current parent version and the latest valid measurements. Every proposal and implementation response cited the corresponding CSV identifiers and metrics.

In round 3, Codex compared the baseline with rejected candidate 2 at 4096 elements. Candidate 2 reduced profiled task duration from 8.229 to 6.042 µs, while event-measured latency increased from 48.492 to 52.111 µs. Based on that comparison, candidate 3 kept the input queues separate and changed only the tiling.

The selected patch modified only `op_host/add_example_tiling.cpp`. It sets `tileNum=1` when the FP32 elements divide evenly across 8 cores and the per-core element count is positive, no greater than 8192, and a multiple of 16. All other inputs follow the original path.

For 1048576 elements, profiled task duration increased slightly. The change in mean event-measured latency at this size cannot be attributed to the tiling optimization. The previous campaign scored 79.4185, so this campaign scored 0.3273 points higher. Measurement variability in both campaigns prevents isolating the effect of profiling itself.

### Official result and deliverables

- **Score and stopping condition.** The final result was `official_score=79.74578631747846`, which was 5.2542 points short of the target of 85. The workflow recorded `stop_reason=evaluation_cycle_budget` and `target_achieved=false`.
- **Verification and installation.** The `--verify` command exited with code 0, the independent verdict was `pass`, and the workflow completed normally. The selected version was reinstalled. The device object file hash matched the selected installation. That hash alone cannot verify the identity of the host-side tiling library.
- **Source snapshot**
  `$RUN/workflow/crc-campaign/snapshots/0f8da8b446454a5994f1b004d716875d`
- **Official report**
  `$RUN/workflow/crc-campaign/reports/0f8da8b446454a5994f1b004d716875d-2.json`
- **Supporting files.** The [selected patch](winner.patch) passed `git apply --check`. The original workflow evidence file `workflow-evidence.json` includes references cited by each role and hashes of the configuration and reports. The raw reports and CSV archive `profiling-evidence.zip` contains the profiling data, candidate patches, and contracts.

> Publication note. Host and container names have been omitted. `$RUN` and `$SOURCE` stand for the original experiment and baseline directories. Raw logs and captures remain external. See the [experiment record](../../.agents/experiments/exp-20261217-add-example-310p3.yaml) for digests and the [reproduction guide](README.md) for a fresh run.

# Long-Running Matched A/B Campaigns

## When to use

Apply when an end-to-end optimization must be proved on an exclusive remote
NPU lease over hours or days, especially plugin/optimization arm versus native
stack. Practice source: `exp-20261209-hypic-independent-tp4` (HYPIC plugin vs
plain vLLM-Ascend 0.30, Qwen3.6 27B BF16, TP4 on physical NPU 2-5, 32K input /
1024 output, 40 requests, concurrency 16), continued across a 48h window and a
+24h extension.

A campaign is two independent gates, never one:

```text
performance gate: measured output throughput, repeatable across matched pairs
quality gate:     task accuracy on a frozen dataset, same launch contract
```

## Preregister before dispatch

Record in the experiment yaml and the active workstream handoff:

- metric definition: `output_tokens_per_second` measured from server counters
  or response usage, not pair labels or framework self-reports;
- pair design: three matched pairs with alternating arm order (A/B, B/A, A/B);
- smoke plan: a small real subset per arm, before any full run;
- frozen evaluator input: dataset path, sha256, row count, prompt hash,
  temperature, stop sequences, max output length, concurrency, seed;
- stage naming, artifact roots, cleanup commands and lease stop time;
- acceptance and abort thresholds, including the per-pair sign rule.

## Success lessons

1. **Matched pairs with alternating order are the repeatability guard.** Three
   pairs on the same source and launch produced +13.81%, +16.03%, +9.37%
   (mean +13.07%). An earlier less-controlled single comparison produced
   +4.33% and did not reproduce; treat one pair as screening only.
2. **Measure steady-state decode throughput.** Fix input length, output length
   and concurrency so the metric measures the optimization under test, not
   scheduling noise. Report every pair, not only the mean.
3. **Anchor correctness before timing.** A 4096-row qualification receipt
   (sha256 prefix `04680cf1`) proved output identity while the same source was
   timed without readback. Timing an unqualified binary is not evidence.
4. **Smoke first, and reuse valid smoke evidence.** Candidate smoke exited 0
   with accuracy 100% (2/2); native smoke produced accuracy 100% (2/2) and
   `finish_reason=stop` with the evaluator prompt hash recorded. Valid smoke
   artifacts were reused to dispatch the v7 full arms directly instead of
   re-running smokes.
5. **Evaluator input is the raw frozen dataset.** The v012 manifests were not
   the evaluator input format; the raw GSM8K `test.jsonl`
   (sha256 `3730d312...`, 1319 rows) is the frozen-protocol input. Both arms
   must run the same evaluator with the same prompt and stop contract.
6. **Bind evidence to hashes and stage directories.** Every claim names the
   stage directory, the exit code file, the dataset/prompt sha and the
   experiment id; summaries without these links are not admissible.

## Failure lessons

| Symptom | First fault | Durable rule |
|---|---|---|
| Arm stage exits 143 and relay stops, while the model server is still alive | `kill -- -$PGID` in the arm wrapper terminated the wrapper itself because the server was never `setsid`-detached | Start the server with `setsid`; when killing, target the server's port/PID, not the wrapper's process group. Never `pkill -f` a pattern that matches your own command line. |
| Orphan server holds the port and NPU memory after a failed arm | Cleanup only targeted the wrapper, not the child server | After every arm, prove port free, PID gone and NPU free; add a port-scoped `pkill -f "api_server --host 127.0.0.1 --port $PORT"` fallback. |
| Relay waits forever although the arm finished | Runner-format stage directories write `exit_code` only for `main_admit` stages | Relay must `resolve()`-poll for stage directory creation and `wait_exit` for `exit_code`; never assume a fixed path or immediate file presence. |
| First comparison looked positive but did not reproduce | Single comparison, no alternating order, uncontrolled warm-up | Require three alternating-order matched pairs before any acceptance claim; preserve the failed comparison as negative history. |
| Historical protocol reproduction silently unavailable | 0.8.5 stack and checkpoint absent on the host; LongBench-v2 fetch failed | Verify runtime availability and data presence before promising a protocol; record the gap as pending re-baseline, never as a quality result. |
| Lease integrity checks fail after a window extension | `window.json` was rewritten without updating the admission integrity fields | After editing `boottime_stop_seconds` / `utc_stop`, recompute `window.bytes` and `window.sha256` in `YYP_LEASE_CONFIG.json` before dispatch. |
| A failed gate tempts a threshold change | Pressure to finish the campaign | Diagnose the first fault, fix the mechanism, rerun the same gate; do not loosen thresholds or drop negative results. |

## Relay and admission pattern

- MAIN remains the sole admission controller; a new authorization opens a new
  continuation root and leaves old batches immutable.
- Dispatch long work detached (`setsid` + `nohup`) with a lease-length
  `timeout`; the tracking exec may time out while the detached relay survives.
- The relay logs a timestamped start line naming reused smoke evidence, then
  each arm's stage directory, and finally the terminal exit codes.
- Resolve stage directories by polling; read `exit_code` only after the runner
  writes it. Do not infer success from log text.
- Cleanup is part of the arm, not an afterthought: port, PID, NPU memory, and
  the next arm's preflight must be proven before dispatch.

## Preflight checklist

```text
[ ] lease stop time and admission integrity hashes verified
[ ] no orphan server: port free, PID absent, NPU free
[ ] smoke evidence valid per arm (exit code and accuracy)
[ ] frozen evaluator input sha256 and prompt hash recorded
[ ] three-pair alternating order and per-pair reporting planned
[ ] relay detached with setsid and lease-length timeout
[ ] stage-exit polling contract implemented
[ ] cleanup commands and evidence paths written in the handoff
```

## Verification

- `./scripts/validate-mst.sh` passes after any skill or registry change.
- `git diff --check` is clean.
- The ingestion quality gate is answered: trigger (long-running matched A/B
  campaign), different action (preregister pairs, smoke, frozen input, detached
  relay, explicit cleanup), destination (this reference plus the tuning-loop
  skill section), verification (validate-mst and the preflight checklist).

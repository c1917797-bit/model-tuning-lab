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
[ ] NPU actually free between arms (npu-smi shows no workers), not just API-exit
[ ] stage directory created within seconds of launch (admission acceptance proof)
[ ] cleanup commands and evidence paths written in the handoff
```

## Verification

- `./scripts/validate-mst.sh` passes after any skill or registry change.
- `git diff --check` is clean.
- The ingestion quality gate is answered: trigger (long-running matched A/B
  campaign), different action (preregister pairs, smoke, frozen input, detached
  relay, explicit cleanup), destination (this reference plus the tuning-loop
  skill section), verification (validate-mst and the preflight checklist).

## Operational addenda (2026-12-14, yyp/ch910 campaign)

- Graceful exit is not guaranteed: after the candidate arm's evaluator returned,
  the API server's TP workers still held ~25 GB on each NPU, and the next arm's
  admission was rejected with "card N has a process or cannot be verified".
  Prove NPU release with npu-smi before dispatching the next arm; an admission
  rejection never writes exit_code, so a relay blocked on exit_code hangs
  forever. Bound wait_exit and treat a missing stage directory as rejection.
- Admission is a separate working directory: main_admit.py lives in the
  device-admission workstream directory, not in the continuation root, and the
  relay must cd there before invoking it. A wrong cwd fails with
  "can't open file" and no stage directory is ever created; verify the stage
  directory exists within seconds of any launch.
- GitHub push from the tuning host: outbound port 22 is blocked, so SSH remotes
  must use ssh.github.com:443. Push with a dedicated deploy key via
  core.sshCommand ("ssh -p 443 -i <key> -o IdentitiesOnly=yes") against
  ssh://git@ssh.github.com:443/<owner>/<repo>.git instead of editing the origin
  URL; then verify the remote ref equals local HEAD.
- Gateway peer identity churn: the same tuning host appears under rotating
  logical gateway IDs and its device name may be renamed mid-campaign
  (yyp -> ch910). Resolve the peer by device name at the start of every session
  and treat previously recorded peer IDs as aliases of one filesystem; re-check
  files, not identities, before resuming.

## Decode graph enablement root cause (2026-12-14, vllm-ascend v0.23.0)

- FULL_DECODE_ONLY with torch.compile disabled (compilation_config "mode": 0) crashed every
  rank at capture: full_graph_fia dereferenced None graph params (AttributeError workspaces).
  Instrumented reruns proved set_graph_params never executed in the workers, while the
  capture machinery itself ran: _use_aclgraph() additionally required mode == VLLM_COMPILE
  and gated set_graph_params, but the capture path (dispatcher + ACLGraphWrapper) activates
  on cudagraph_mode != NONE alone. One-line fix: drop the mode == VLLM_COMPILE condition in
  _use_aclgraph (model_runner_v1.py; pristine backup + patched sha recorded in the
  continuation root DBG_GRAPH_ROOT_CAUSE_20261214.md).
- Method that closed it in one pass: (1) hash-compare the recorded builder shas against the
  on-disk files to exclude patch interference, (2) rerun the exact config with the plugin
  environment stripped to split plugin-vs-upstream in a single variable, (3) temporary DBG
  prints at the getter and the crash frame to identify which branch produced None, (4) fix
  the narrowest gate and re-verify capture 5/5 plus a real decode request. Keep debug
  reruns short (timeout 300-600s) and restore instrumented files from backups before the
  fix run so the fix diff stays minimal.
- A "native only" probe claim based on request tags is not plugin-free: check whether the
  plugin's forward wrappers are loaded in the worker (PYTHONPATH/VLLM_PLUGINS) before
  attributing a crash to the upstream stack.

## Decode graph qualification outcome (2026-12-14)

After the one-line _use_aclgraph fix, the native decode graph route passed the frozen
GSM8K protocol end to end: smoke 64 rows 96.875%, short 400 rows 97.25% (paired vs eager
4-0 discordant), full 1319 rows 96.1334% vs eager 96.2851% (delta -0.15pp, 95% CI
[-0.70, +0.40], McNemar p=0.79, documented non-inferiority rule pass), with ~2.9x
evaluator wall-clock speedup at near-identical completion tokens. Wrapper lesson: building
server argv through eval strips the inner double quotes of a single-quoted JSON
--compilation-config value; launch without the eval layer or pre-escape the quotes.


## Graph-path HYPIC campaign addenda (2026-12-15/16, ch910 TP4)

Performance outcome first, so the lessons below have a frame: the paper-derived HYPIC
worker on the decode-graph route reached +35.13% matched-pair throughput (three pairs
+35.18/+35.21/+35.00, 40 x 32K/1024, C16) against the plain graph server, with TTFT
-48% and TPOT -23%; the eager route had stopped at +13.07%. Graph alone moved native
TPOT 265ms -> 105ms (k ~2.5). Lesson: projection tables must model the TPOT delta as a
function of prefill share; keeping the eager TPOT delta (-9.7%) predicted +22.5% while
the measured TPOT delta (-22.8%, fewer prefill stalls of decode) gave +35%.

- Pinned-source guards fire correctly after a runtime fix. The plugin refused with
  "mismatched Ascend source" because the driver pinned the pre-fix model_runner_v1.py.
  Never edit the frozen family in place: copy to a new family, rebase only the pin, and
  prove the pin differs from disk by exactly the validated fix (re-insert the removed line
  into a temp copy and check the sha equals the old pin; keep the backup sha as second
  witness). Record old/new launcher sha; a source_hash() that excludes the driver keeps
  the plugin identity stable across the rebase.
- A plugin ledger that equates count / num_decodes / len(query_start_loc) with the
  scheduled set is eager-only. Under FULL decode graphs the runner pads rows and the
  vllm-ascend FA metadata appends a dummy request (TND constraint), so the GDN metadata
  reports num_decodes = padded count. The invariant fails only when plugin state (pending
  handoffs) makes it touch pure-decode replay steps, so it can pass a whole native arm and
  crash late in the HYPIC arm. Fix shape: build the ledger from real rows
  (size == attention.num_actual_tokens, num_decodes = size for padded steps, require
  recurrent.num_prefills == 0 and num_decode_tokens == size), keep tensor-shape checks on
  the padded count, and let the handoff path run on the replayed step.
- Diagnose before patching: a failure-only dump written before each raise, plus a per-frame
  trace in a diag-only family, turned a four-rank identical ValueError into numbers in one
  run (count 16 vs size 12 vs num_decodes 16). Patching pitfalls seen: a helper appended by
  heredoc lacked "from pathlib import Path" and swallowed its own NameError (test the helper
  offline and write an error side-file first); inserting a call before a raise with an
  8-space needle matched a 12-space line as a substring and made the raise unconditional
  (capture indentation with a regex, then ast.parse and diff before running).
- Host facts (ch910): no ss(8) exists, so port_pids() is a no-op in every older arm script;
  use a bind probe and clean up by process group. main_admit.py lives in the lab workstream
  directory, not under ~/ascend, and requires the lease scheduler state dir to be 0700.
  A driver run without a screen manifest imports transformers: launch it with the
  exact-image interpreter. A relay that resolves the newest stage dir can pick the previous
  failed attempt (exit_code already present) and quit early while the real run proceeds.
- Remote exec hygiene: a command with a 20-40s sleep hangs the gateway for 10-45 minutes,
  and every retry is dispatched server-side (the device lock serialises them into empty
  evidence shells). Before resending anything, read state only (stage dirs, exit codes,
  api_server processes, NPU memory); keep exec under ~20s with no sleep, launch with
  setsid nohup and poll.
- Two-arm quality gates at C16 have a noise floor larger than sub-0.5pp effects: two
  identical plain-graph runs differed by -0.53pp (CI excludes 0), 30% of chain-of-thought
  texts differed at temperature 0, and 19 flip questions produced the entire variation.
  A "plugin loaded, zero hit receipts" arm does not exercise the plugin compute path.
  Measure a same-configuration rerun (noise floor) before attributing a delta, and use
  deterministic batching or in-server paired task quality for effects near the floor.
  Keep the documented CI formula with the gate file so the verdict is reproducible.


## Historical-alignment arms (2026-12-16, graph route)

- Async scheduling (the historical service condition) is compatible with the plugin on the
  graph route after its own readback qualification: three pairs +37.93/+38.33/+37.85%
  (mean +38.03%), native 118.6 tok/s at TPOT ~97ms, candidate ~164 tok/s. Qualify every new
  server-flag combination before timing it; never reuse a qualification from another flag set.
- Baseline native prefix caching OFF (the historical controller condition) is a negative
  result for this implementation. Without the 3072-token prefix hit the 32K prompt must be
  chunked under a 30000 budget and the first-chunk boundary moves with the number of
  concurrent decodes, so only 20/40 (budget 30000) or 32/40 (budget 34816) requests could hit
  and the all-hit verification failed. Treat a controller-condition change as new plugin
  work, not as a rerun. Driver facts: /reset_prefix_cache returns 404 when prefix caching is
  off, and the screen protocol requires matched native prefix hits by design.
- main_admit.py holds a reservation claim while its child runs and rejects a second
  admission with 75 ("another TP4 reservation has priority") instead of queuing. A relay must
  wait until no admission is running before asking; its --wait-seconds only covers a group
  lock held by non-admit processes. Run it synchronously: it blocks and returns the child rc.


## Graph-route campaign ledger: success and failure patterns (2026-12-16)

Session facts (ingestion summary): the goal was to reproduce the historical +36%
"piercing" gain of the paper-derived HYPIC worker on the decode-graph route on 4 x 910B4
TP4. Outcome: performance gate +35.13% (three pairs, no-async) and +38.03% (async
alignment); the frozen GSM8K two-arm gate is gate_fail by 0.004pp with a measured noise
floor of 0.53pp; hot-path task quality +0.455pp over 1319 cases; APC-off alignment is a
negative result; a deterministic retest (concurrency 1) completed 2026-12-16: 1319/1319 byte-identical responses, delta 0.0000pp, CI [0,0], gate_pass; plugin again zero hot-path engagement in this gate (no hit receipts).
The code lineage stayed frozen: only driver pins and the padded-decode ledger changed, each
in a copied family (commits f814acb, 2f975d1). Details live in the dated sections above;
this ledger is the index, not a second copy.

Success patterns (trigger -> action -> where the detail lives):
- S1 A historical gain cannot be replayed on its own stack -> decompose end-to-end time
  into prefill share times decode speed and attribute before touching the algorithm; the
  same TTFT halving gave +13% at TPOT 265ms and +35% at TPOT 105ms. (Performance outcome
  paragraph; project HISTORICAL_GAP_ATTRIBUTION_20261215.md.)
- S2 Projection tables must treat the TPOT delta as coupled to prefill share: assuming the
  eager TPOT delta (-9.7%) predicted +22.5%, while the measured -22.8% (fewer prefill stalls
  of decode) delivered +35%. (Same paragraph.)
- S3 The order that caught a tail crash cheaply: reduced-output smoke (20 x 128) -> full
  workload readback qualification (40 x 1024) -> three timed pairs with that qualification
  as --activation-proof. A late crash never reached a timed run.
- S4 A runtime fix meets a frozen plugin through its source pin -> copy the family, rebase
  the pin, prove the old pin equals the fixed file plus the removed line. (Pinned-source
  guards bullet; paper-to-ascend lessons.)
- S5 Before attributing a gate delta -> measure the noise floor with a same-configuration
  rerun and a flip-pattern table over all runs (here 19 flip questions produced the entire
  variation; 30% of chain-of-thought text differed at temperature 0). (Two-arm quality
  gates bullet.)
- S6 The test that exercises a hot path is an in-server paired task quality
  (make_hypic_task_manifest.py then --quality-manifest: warm then candidate per block,
  native/candidate paired at temperature 0); a "plugin loaded, zero hit receipts" arm does
  not exercise compute at all.
- S7 Qualify every server-flag combination before timing it: async scheduling needed its
  own qualification and then gave +38.03%. (Historical-alignment arms section.)

Failure patterns (what went wrong -> do differently):
- F1 Notes carried wrong identities: a recorded source hash (729d43c0) and a runtime path
  (the interpreter instead of its parent directory) were both wrong. Verify recorded
  hashes and paths against on-disk evidence (activation_launch.json, replay receipts)
  before acting, and write identities from evidence files, never from memory.
- F2 The admission tool was not missing; it lives in the lab workstream directory, not
  under the home Ascend tree. Search by file name at depth before declaring a tool absent.
- F3 Diag patches: a heredoc helper without "from pathlib import Path" swallowed its own
  NameError; an 8-space needle matched a 12-space raise and made it unconditional. Test
  the helper offline with the exact failing inputs, write an error side-file first, insert
  with an indentation-capturing regex, and diff before running. (Diagnose before patching.)
- F4 Remote execution: a 20-40s sleep hung the gateway for 10-45 minutes and every retry
  was dispatched server-side into empty evidence shells. Keep exec under ~20s with no
  sleep, launch with setsid nohup, read state only before resending. (Remote exec hygiene.)
- F5 Admission and relays: the scheduler state directory must be 0700; a second admission
  is rejected with 75 instead of queuing; a relay that resolves the newest stage directory
  can pick a previous failed attempt and quit early; this host has no ss(8). (Host facts,
  Historical-alignment arms.)
- F6 Driver paths: without a screen manifest the driver imports transformers, so launch it
  with the exact-image interpreter; /reset_prefix_cache is 404 when prefix caching is off;
  the screen protocol requires matched prefix hits by design. (Historical-alignment arms.)
- F7 APC-off is a negative result for this implementation (chunk-boundary dependent
  eligibility: 20/40 hits at budget 30000, 32/40 at 34816). Treat a controller-condition
  change as new plugin work, not as a rerun. (Historical-alignment arms.)
- F8 Sampled screens cannot be used for output comparison (prefix match median 44 tokens);
  only temperature-0 paired protocols can. When a gate teeters inside its noise floor,
  pre-register a deterministic retest (concurrency 1, same rule) instead of re-rolling.
- F9 Tool-specific (ch910, AWMCP, JavaScript orchestration): bash parameter expansion in
  braces and backticks inside JavaScript template strings break or silently interpolate the
  command; avoid them (cut instead of parameter expansion, base64 for payload text). These
  host and tool notes belong in a ch910 host skill if one is created; until then they live
  here and are marked tool-specific.
- F4a Self-inflicted 6x duplication (2026-12-17): a mutating command wrapped in a multi-peer retry loop executed 6 times because every gateway-empty transport failure had already dispatched server-side; the YAML acceptance outcome entry and a report section were duplicated 6x. Rule: mutating remote commands get exactly ONE attempt on ONE peer; on empty transport, treat state as unknown, verify read-only, and only then repair with an idempotent script. (Remote exec hygiene.)
- S8 Knife-edge gates are resolvable without relaxing anything (2026-12-17): the C16 two-arm gate failed by 0.004pp at the CI lower bound; the pre-registered single-variable retest (concurrency 16 -> 1, same data/evaluator/seed/rule) produced 1319/1319 byte-identical responses, delta exactly 0.0000pp, CI [0,0], McNemar p=1.0 -> gate_pass. Changing the one variable that carries the measured noise, with the verdict rule frozen, converts a disputed gate into the strongest possible evidence. The gate_pass plus the C16 noise floor (-0.531pp) justified flipping stage to graph_family_accepted (maintainer-confirmed).
- S9 Receipts define what a gate measures (2026-12-17): the C1 retest still showed zero hit/warm receipts (worker files empty, replay receipts native-role startup proof only), so the byte-identical outcome proves harness symmetry and determinism, not hot-path quality; the paired in-server task-quality run (+0.455pp) remains the hot-path evidence. Before quoting any gate as plugin-quality evidence, read the engagement receipts first and state what was actually exercised.

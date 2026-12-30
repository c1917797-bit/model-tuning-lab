# Maintainer Takeover Runbook

Use this runbook with `AGENTS.md`, `.agents/HANDOFF.md`, the relevant
branch-local workstream handoff, and the narrow maintainer skills.

**Every model switch** requires the [original query_rewrite.jsonl](../benchmarks/query_rewrite/README.md).
Start locally with `python -B -X utf8 scripts/switch_loop.py joint rewrite inspect`.
At each fixed batch size **1, 5, 8, 16**, run all 357 rows per arm in order.
Report the first 320 and the remaining 37 separately. Use `joint rewrite report`
for both comparisons, first against the new native model and then against the
best previous model. Online concurrency tests and older corrected copies of
the dataset cannot fill these cells. Device runs require separate authorization.

## 1. Start a maintenance session

Read [AGENTS.md](../AGENTS.md), the [handoff](../.agents/HANDOFF.md) and
[branch and archive guide](ACTIVE_WORKSTREAMS.md). Use the
[registry](../.agents/skills.registry.yaml) to select the narrowest applicable
skills. Verify the current checkout before changing anything.

```sh
git status --short --branch
git worktree list --porcelain
git log -8 --decorate --oneline
python -B scripts/verify_main.py
```

A full clone needs Git, Bash and Python 3.10+ with PyYAML 6. The last command
runs the local structural, archive, guide and CPU checks. On native Windows
use Git for Windows. If the archive is missing, see [recovery](ACTIVE_WORKSTREAMS.md).
To check live remote names separately, run `git ls-remote --refs --heads --tags origin`.

Read each affected workstream's task file, handoff and resource claims before
editing. Counts in archived manifests describe their own revisions. If a
new branch appears, compare its scope with yours before integration.

## 2. Choose the evidence required

| Question | Start with | What to verify |
| --- | --- | --- |
| Can I use a host or card? | [Host maintenance](../.agents/skills/chicaihong01-host-maintenance/SKILL.md) and [environment](../.agents/skills/ascend-npu-environment-orientation/SKILL.md) | Fresh route, target identity, authorization, physical process ownership and ports |
| Where is the bottleneck? | [Tuning loop](../.agents/skills/ascend-inference-tuning-loop/SKILL.md) and [optimization](../.agents/skills/ascend-performance-optimization/SKILL.md) | Model architecture, real execution path and measured share of latency |
| Can a candidate be accepted? | [Benchmark evidence](../.agents/skills/ascend-benchmark-evidence/SKILL.md) and [model quality](../.agents/skills/ascend-model-quality-evaluation/SKILL.md) | Comparable baselines, separate performance and quality decisions, rollback |
| Is the patch active? | [Runtime delivery](../.agents/skills/runtime-monkeypatch-delivery/SKILL.md) | Source and patch identity, worker activation, disabled control and clean restart |

Use existing baselines when the task contract and environment match. Preserve
partial or rejected evidence under the original conditions. A device mapping
alone does not establish current usage. Recheck actual workers, claims and
the authorized scope. Do not stop unrelated services or adjust shared pools.

## 3. Live environment orientation

After confirming the current host route and access scope, collect these read-only facts.

```sh
hostname
uname -a
docker ps
npu-smi info
ss -lntp
grep -E '^(MemTotal|MemAvailable|Hugetlb):' /proc/meminfo
```

For the historical 1 GiB HugeTLB pool, inspect the 1 GiB sysfs entries rather
than relying only on the default 2 MiB `HugePages_Total` fields in
`/proc/meminfo`.

Also record:

- model/tokenizer revision or content hashes;
- dtype/quantization;
- vLLM and vllm-ascend;
- PyTorch and torch-npu;
- CANN, driver, firmware;
- container image digest;
- NPU model/count/topology;
- CPU/NUMA affinity;
- full launch command;
- exact target NPU process proof.

Substantive environment drift requires a new baseline.

## 4. Git/workstream routing

Repository policy is `commit_implies_push` with non-trivial branch-first
routing.

Use direct `main` only if every direct-primary exception in
`.agents/git-policy.yaml` holds. Performance evidence, shared handoff truth,
multi-file changes, long-running work, and protected paths require a named
`work/*` branch and independent worktree.

Before implementation:

1. fetch origin;
2. prove primary divergence `0 0`;
3. create one stable task id/work branch/worktree;
4. declare claims and freeze constraining hashes;
5. create the branch-local start state;
6. validate;
7. commit and push the remote start checkpoint;
8. verify local HEAD equals its workstream upstream.

Do not begin protected-path/product edits before step 8 succeeds.

## 5. Experiment contract

Use IDs such as:

```text
exp-YYYYMMDD-name
```

Each experiment record must predeclare:

- bottleneck hypothesis;
- objective;
- one primary variable;
- correctness guardrails;
- acceptance threshold;
- regression threshold;
- abort conditions;
- benchmark command and fixed workload;
- warmup;
- repetitions;
- rollback.

Expected lifecycle:

```text
planned -> baselined -> attempted -> verified -> measured -> decided
                                                        -> recovered (if needed)
```

Commit and push each coherent tuning stage. Preserve failed/rejected evidence;
recover failed active code in a later checkpoint rather than rewriting history.

## 6. Benchmark evidence gate

Do not claim an improvement until baseline and candidate are apples-to-apples.

Cover as applicable:

- cold: load, compile, first request, first token;
- steady: throughput, TTFT, TPOT, latency distributions;
- boundary: batch, context, concurrency, memory/OOM;
- lifecycle: restart, cache, long run, recovery;
- resources: HBM, NPU utilization, CPU, RAM, I/O, power, process count.

Use repeated runs and report dispersion/tails (for example p50/p95/p99) rather
than a single lucky measurement.

## 7. Profiling workflow

For the current vLLM-Ascend stack, first use its integrated
`torch_npu.profiler` path. The source baseline uses Level1 + PipeUtilization.

Rules:

1. warm first compilation/JIT outside the measured window;
2. profile Prefill and Decode separately unless comparison is the purpose;
3. keep the capture bounded;
4. immediately validate output completeness;
5. keep large raw traces under `/cache`, not Git.

Inspect in this order:

1. timeline gaps and serialization;
2. per-step latency;
3. top operator total time;
4. top kernel total time/call count/shapes;
5. AIC MAC / MTE / AIV pipeline ratios;
6. HCCL communication and compute overlap;
7. CPU/NUMA/scheduler correlation;
8. map the hot path to `vllm-ascend`, `ops-transformer`, or a system setting;
9. compare with `cann-recipes-infer` when useful.

## 8. Artifact policy

Put large raw artifacts in persistent `/cache` storage:

- profiler raw trees;
- trace JSON/DB bundles;
- CANN dumps;
- large benchmark logs;
- model/data payloads.

Commit only maintainable evidence:

- environment snapshot;
- commands/config;
- aggregate tables;
- hashes;
- artifact paths;
- compact analysis;
- experiment decisions.

Never commit credentials, `.ssh`, shell history, private certificates, model
weights, datasets, or generated multi-GB outputs.

## 9. Hugepage safety gate

Do not reduce the 1 GiB HugeTLB pool until all of the following are proven:

- current hugepage consumers are identified;
- OVS/DPDK/VNF dependency is understood;
- only genuinely free pages are targeted;
- network/workload health checks are prepared;
- per-NUMA before/after state is captured;
- rollback is defined.

The fact that hugepages are free inside the pool is not approval to release
them.

## 10. End-of-turn handoff gate

Before leaving non-trivial work:

1. update branch-local HANDOFF with exact state and resume point;
2. update durable lesson/runbook only when future behavior actually changed;
3. run required validation;
4. commit and push according to policy;
5. leave a clean worktree or an explicit recovery command;
6. if integrating, reconcile global `.agents/HANDOFF.md` on the final target
   tree and bind validation to the exact source/target commits.

A new maintainer should be able to answer from Git alone:

```text
What is integrated truth?
What workstream is active?
What resources does it own?
What succeeded?
What failed and why?
What is only a known risk?
What validation actually ran?
What is the next safe high-value action?
```

## 11. Paper-to-Ascend applicability gate

Before opening a paper implementation workstream, answer these in Git:

1. **Architecture fit:** does the installed checkpoint actually contain the
   mechanism the paper needs (for example MTP head, MoE experts, quantization
   metadata, sparse structure, or compatible attention form)?
2. **Inference-time fit:** can the method be tested without retraining under the
   user's current scope? If retraining is required, stop unless explicitly
   authorized.
3. **Bottleneck fit:** what measured Decode/Prefill/kernel/system bottleneck is
   the paper expected to improve?
4. **Production path:** does the installed vLLM/vLLM-Ascend/CANN stack already
   expose a usable implementation seam? Prefer built-in exact paths before
   authoring new kernels.
5. **Decision scope:** predeclare whether the first result is router/operator,
   block, or full-model evidence; never overstate a narrower result.
6. **Resource isolation:** reserve a concrete NPU/port/CPU set and prove it live
   before baseline and candidate runs.

Choose a candidate from the current task's checkpoint and measured bottleneck.
Earlier Qwen3.5 MTP and Dynamic MoE decisions belong to those experiments.
The [September resource snapshots and original scope](https://github.com/c1917797-bit/model-tuning-lab/blob/5c8bb986d550842dafaffd34204d67b293b5c2d3/docs/RUNBOOK.md)
are retained for historical comparisons. They confer no device lease.

# CannBot workflow on an Ascend host

Use this route for an authorized Ascend C campaign. Read the selected
plugin's installed SKILL.md and CLI help. The example uses official
[cann/cannbot](https://gitcode.com/cann/cannbot) master at
`3ed28649926e25b3ff425b049334026ec2a64d92`, including
`plugins-community/kernel-target-driven-rsi` and
`harness/workflow-orchestrator`. Use the operator's official upstream
(for example [cann/ops-transformer](https://gitcode.com/cann/ops-transformer)).
Record both commits, local diffs, installed engine and config digests.

## Prepare a fresh project

Use Linux with a reserved device and matched runtime, build tools, Python,
Node and a working provider CLI. Prove the compiler and loaded libraries in
the actual child process. Check provider access with a representative tool
call in the project directory. A short text response can precede a rejected
tool request. Exclude credentials from prompts, logs and Git.

Set `bot` to an absolute, clean official checkout and `project` to a new,
dedicated absolute directory. These install commands are for a fresh root.

```bash
set -eu
: "${bot:?}" "${project:?}"
cd "$bot"
git remote get-url origin
git rev-parse HEAD
test -z "$(git status --porcelain)"
test ! -e "$project"
mkdir -p "$project/work"
node script/bin/cannbot.js install kernel-target-driven-rsi \
  --source "$bot" --tool opencode --target "$project"
harness="$bot/harness/workflow-orchestrator/scripts"
plugin="$project/.cannbot/plugins/kernel-target-driven-rsi"
work="$project/work"
root="$work/crc-campaign"
test -f "$plugin/scripts/run_workflow.py"
ln -s "$bot/harness/workflow-orchestrator" "$project/.agents/skills/workflow-orchestrator"
cd "$project"
python3 "$harness/link_agent_config.py" --start-dir "$project" --work-dir "$work"
```

For a multi-core standalone 310P3 campaign, check the
[separate collection route](standalone-310p3.md) before preparing inputs.
Its AddExample example uses the official harness with a project-owned
adapter and Codex. The 910 plan preparation below has a different scope.

## Prepare inputs only when missing

For a standalone operator start from `config/campaign.standalone.example.json`
and `docs/standalone.md` in the pinned plugin. Write the operator-specific
build, install and evaluate adapter. Pin its digest. Supply one case per
observed shape and attribute combination. Carry each case ID into the report
with a boolean `passed` and positive, synchronized `elapsed_us`. Inspect the
actual dispatch and compare each output to the oracle before trusting scores.

For a **fresh** Ascend C 910 campaign set absolute paths to the campaign,
buildable source, full case plan, new reference and profile cache. Select the
actual SoC. Use the plugin's documented target-specific mode on other devices.

```bash
: "${campaign:?}" "${source_dir:?}" "${plan:?}" "${reference:?}" "${cache:?}" "${soc:?}"
test ! -e "$reference"
python3 "$plugin/scripts/prepare_reference.py" --campaign "$campaign" \
  --baseline-source "$source_dir" --plan "$plan" --output "$reference"
(cd "$plugin" && python3 -m cost_model.initialize --soc "$soc" \
  --cache "$cache" --plan "$plan" --mskpp-sync)
```

Set `profile` to the exact generated fingerprint's profile.json. Confirm
coverage for every case and operation. Hash all inputs. Record generated
files, assumptions and unresolved issues at the plugin's input checkpoint.
Test that executor and verifier can read the authorized inputs within the
project without granting broad permissions. Skip preparation when resuming.

## Check standalone scoring before retries

On the analysis machine, use exported copies of the campaign and an
uninstrumented report from that same setup. Confirm the actual plugin
revision first. A local Codex session does not identify the model used
by the implementation step. Record the harness entry point, effective
provider and model for exploration, implementation and verification from
the role logs. Mark unobserved values unknown.

```bash
# Example for ba2de6e. Use the script in the maintainer checkout offline.
python3 .agents/skills/ascend-operator-optimization/scripts/check_score_inputs.py \
  --campaign "$campaign" --scoring-revision ba2de6e --report "$report"
```

Omit `--report` for a static check. Exit 0 means the supplied sample is in
range, or that all positive times are in range for the static check. Exit 1
requires measured timings. Check a matching prior report or the first baseline
before approving more retries. Exit 2 flags invalid inputs or an out-of-range
case. Check `invalid_cases` and the per-case `denominator_us` for a numeric
failure. The check neither changes the campaign nor authenticates the report.

- Use the **pinned** formula below. For raw baseline R, effective anchor B
  and target T, require `0 < T < B`. Each measured time E must also satisfy
  `E > max(0, 2T - B)`. A faster measurement can cross this lower bound.
- On the 310P3 scoring revision B was 0.70 R. Setting T to 0.85 R fails
  immediately. At N=65536, R=84.840 µs and T=58.540 µs pass the anchor
  test but require E above 57.692 µs. The first 55.297 µs sample and all
  nine repeats failed that condition despite passing correctness.
- If an unchanged baseline fails this check, preserve the first failing
  report, ID, E, B, T and denominator. Do not prescribe more identical
  retries. At the next safe controller checkpoint, diagnose the contract
  and disclose the remaining budget. Never edit a live or sealed campaign.
  With approval, keep the old measurements and create a separately sealed
  campaign. This example used T=0.35 R so B=2T to displayed precision.
  That choice changes scoring, is specific to this revision and does not
  define a required speedup. Do not rank scores across changed targets.

## Launch once or monitor an existing run

Before resuming, inspect `work/.workflow/status.json`, live process ownership,
`root/optimization/state.json` and the real path of `root`. If active, monitor
only. A master checkout and a locally patched engine may have the same Git
commit and different digests. Never rewrite a pin to make resume succeed.
Retain existing reports and baseline when required. For an incompatible
engine, isolate installation checks and report what cannot be resumed.

For a new campaign set `campaign`, `source_dir`, `reference` and `profile` to
the four absolute paths. Include the task-specific criteria from the skill
in `contract`. Record any explicit config and agent settings overrides and
carry them through to the runner.

```bash
: "${campaign:?}" "${source_dir:?}" "${reference:?}" "${profile:?}" "${contract:?}"
prompt="Use $plugin/scripts/run_optimization.py --campaign '$campaign' --baseline-source '$source_dir' --reference '$reference' --profile '$profile' --root '$root' --agent-provider opencode. Keep the inputs and budget fixed. Only implement generates candidate source. Wait for exit and verify publication. $contract"
python3 "$plugin/scripts/run_workflow.py" --orchestrator "$harness/orchestrator.py" \
  --yaml "$plugin/workflows/kernel-target-driven-rsi.yaml" --work-dir "$work" \
  --provider opencode --prompt "$prompt"
```

Check `python3 "$plugin/scripts/monitor_run.py" "$root"` about every ten
minutes during long runs. If files stop changing, check the exact process,
session logs and retry budget before recovery. Never kill processes by name.
Keep the following evidence separate.

| Stage | What to check | On failure |
| --- | --- | --- |
| Installation | Installed plugin, linked harness and both agents visible | Record install-only scope |
| Exploration | Parse complete JSON after the writer exits, respect per-stage idea limits and field ownership | Retain invalid proposals and error, retry the responsible role within budget |
| Ranking | Check each case and tile range, shape and resource constraints | Treat uncertain ranking or retained reference as unmeasured |
| Implementation | `implementation.json` in candidate source root, selected contract digest and executable line mappings match | Return to implement, preserve error and any human assistance |
| Measurement | Binary activation, independent correctness, all required reports | Incomplete reports cannot establish a score gain |
| Publication | Runner exit, result, independent verification, harness verdict | Keep direct execution, custom executor and default agent pair distinct |

For example, the observed schema puts `slots` and `tiles_per_core` on
the group. Putting them on a phase failed before measurement. On 256 rows,
32 cores with four one-row tiles cover only 128 rows. Even when the product
is sufficient, test the actual indices for gaps, duplicates and tails.
A truncated handoff during an active write is provisional. For a provider
error, preserve the failed attempt, check tool access and bounded retries.
Do not weaken the verifier or widen permissions to obtain a verdict.

## Verify and report

Once the runner exits with a published result, use the same agent settings
if supplied. Inspect `optimization-result.json` and the separate verdict in
`work/.workflow`. Save winner, official score, stop reason, source snapshot
and report references. Check the target and task oracle separately.

```bash
test -f "$root/optimization-result.json"
python3 "$plugin/scripts/run_optimization.py" --verify --campaign "$campaign" --root "$root"
```

For the standalone repeated-confirmation schema, run this optional read-only
check from the lab repository with absolute paths and a one-based measured
cycle. It can also audit a completed comparison while a later cycle runs.

```bash
python3 .agents/skills/ascend-operator-optimization/scripts/audit_confirmation.py \
  --campaign "$campaign" --root "$root" --cycle 2
```

Select the scoring revision from the pinned plugin source before replay.
The default `--scoring-revision 3ed2864` uses B = baseline_us, as in the
original mRoPE example. For CannBot `ba2de6e` pass
`--scoring-revision ba2de6e` to use B = 0.7 × baseline_us. Check
`cost_model/standalone.py` and `cost_model/scoring.py` at other revisions.
Both paths require B > T > 0 and E + B − 2T > 0 for each measured E.
Never choose a formula by trying versions until a score passes.

The check supports positive anchors and the selected standalone formula. It matches case IDs,
replays every score from report timings and checks the confirmation against
the campaign digest and recorded config. It does not authenticate the files.

Exit 0 means the strict score margin passed, 1 means measured but unconfirmed,
and 2 means invalid, incomplete or unsupported evidence. Decimal quantities
are emitted as strings. Compare the minimum candidate score against the
maximum parent score at the pinned threshold without rounding for display.
Confirm with the exact installed plugin whenever numerical boundaries or
versions differ. The script cannot prove a binary ran, resolve an oracle
mismatch or issue a workflow verdict.

For the [recorded example](../../../experiments/exp-20261217-mrope-double-buffer.yaml),
only one of seven cases met its target on both candidate runs. The adapter
allowed wider error than the task and one declared flag was ignored. Keep
the case matrix and independently checked outputs beside the score summary.

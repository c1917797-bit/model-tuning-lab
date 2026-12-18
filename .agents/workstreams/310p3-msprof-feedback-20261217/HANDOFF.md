# Standalone profiling on Ascend310P3

## Scope

Base `14bdbfe4ff40ae8acd80153a79378820191d8117`. Add measured standalone guidance to
the existing operator skill. The live campaign was independent of this
checkout. All maintainer replays consume local copies of completed outputs.

## Evidence

See the [practice iteration](../../evals/practice-iterations/310p3-msprof-feedback-20261217.yaml)
and [operator decision](../../experiments/exp-20261217-add-example-310p3.yaml).
The 310P3 comparison passed the official margin. Service impact remains
unknown. Do not compare its speed to the unrelated mRoPE workload.

## Validated product

`5d722f570d8285166066ad6386c7f97c2821cc14` passed the 30-skill structural check,
10 registry tests, 13 standalone CPU controls, nine historical operator checks and seven lesson
tests. The ten local CSV replays, nine valid reports, both confirmation
outcomes and five-size means matched the external campaign. A deliberate
revision mismatch was rejected. The offline preflight caught the passing
but unscorable 65536-element case in all ten early reports.

## Next action

Integrated source `aa7e81920c6aa91f5377e9f7c36227ae4a56abe5` against
`78f5f9caa5db13d2fd50a015276214b9a43fb4be` after the registry update.
See the [integration evidence](integration-evidence.json) and use the
offline checks for exported reports. Keep the original mRoPE decision
and recheck the actual scoring revision for any new experiment.

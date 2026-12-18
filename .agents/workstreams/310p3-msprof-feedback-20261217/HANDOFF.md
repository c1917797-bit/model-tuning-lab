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

Main added registry governance after the original review. Check the target
against `78f5f9caa5db13d2fd50a015276214b9a43fb4be` and re-run
[the declared gates](task.json). Keep the original mRoPE decision and
the boundary between host execution and offline lesson capture.

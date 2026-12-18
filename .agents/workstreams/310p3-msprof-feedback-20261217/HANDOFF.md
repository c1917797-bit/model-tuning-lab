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

`a8d80a7507a30e6c08e2e998ad17ef15e8d20491` passed the 30-skill structural check,
13 standalone CPU controls, nine historical operator checks and seven lesson
tests. The ten local CSV replays, nine valid reports, both confirmation
outcomes and five-size means matched the external campaign. A deliberate
revision mismatch was rejected. The offline preflight caught the passing
but unscorable 65536-element case in all ten early reports.

## Next action

The workstream is ready for serialized integration. Fetch its tip, check
the target against `14bdbfe4ff40ae8acd80153a79378820191d8117` and re-run
[the declared gates](task.json). Keep the original mRoPE decision and
the boundary between host execution and offline lesson capture.

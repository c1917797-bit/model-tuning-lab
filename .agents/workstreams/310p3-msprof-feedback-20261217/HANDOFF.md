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

`f1fe79d5fa45b736233a6b8e2c00c7dcdbe8cad0` passed the 30-skill structural check,
nine new CPU controls, nine historical operator checks and seven lesson tests.
The ten local CSV replays and both confirmation outcomes matched the
external campaign. A deliberate revision mismatch was rejected.

## Next action

Revalidate the added score preflight and case evidence before integration.
Fetch the updated tip, check
the target against `14bdbfe4ff40ae8acd80153a79378820191d8117` and re-run
[the declared gates](task.json). Keep the original mRoPE decision and
the boundary between host execution and offline lesson capture.

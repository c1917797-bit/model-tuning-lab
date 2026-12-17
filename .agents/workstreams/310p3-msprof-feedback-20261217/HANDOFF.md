# Standalone profiling on Ascend310P3

## Scope

Base `14bdbfe4ff40ae8acd80153a79378820191d8117`. Add measured standalone guidance to
the existing operator skill. The live campaign was independent of this
checkout. All maintainer replays consume local copies of completed outputs.

## Evidence

See the [operator decision](../../experiments/exp-20261217-add-example-310p3.yaml).
The 310P3 comparison passed the official margin. Service impact remains
unknown. Do not compare its speed to the unrelated mRoPE workload.

## Next action

Run the checks in [task.json](task.json), bind them to the product tree
and reconcile the proposed lessons through the integrator.

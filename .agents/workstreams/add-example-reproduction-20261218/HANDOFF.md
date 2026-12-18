# AddExample reproduction

The 310P3 operator decision is already on main. Package its reports and source
inputs for independent replay. Preserve the measured baseline and score,
and keep all new builds in fresh directories. No device work is in scope.

Validated product `fa098aa08c6f495767906914b847fb2747e862e0` against
`dc7be1f8eba70e07c9c31649b6d72bc9f25d00af`. See the [case](../../../examples/add-example-310p3/README.md)
and [evidence](integration-evidence.json). The direct pair runner requires
an isolated NPU container. CPU replay covers the source changes, the full
event tables and the archived evidence. It does not repeat installation.

Integrated source `8f038eb46a07ccf00440c083b97011cdc719eefb` is retained on main.
The temporary work branch and worktree can be removed after remote verification.

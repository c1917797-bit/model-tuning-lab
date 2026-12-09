# Repository governance — 2026-12-09

Completed / ready for serialized integration. Start base 23ec33d7.
Remote start ad40abcd; revalidated lesson source 816bcb1b merged in bd4479d0.
Only documentation, checkout line-ending policy and additive lesson metadata.
No device execution or experimental code integration.

Exact lesson source verifier, 7 tests and 29-Skill structure passed.
Windows CRLF conversion initially broke the raw review digest; original Git
bytes restored and tests passed. New .gitattributes prevents recurrence.
Historical verifier and expected digests are unchanged.

Use inventory.json and docs/REPOSITORY_GOVERNANCE_20261209.md for retention.
Preserve yyp's clean local d8c3ffd1 branch (no upstream, 330 commits beyond DAMP)
and all ten other experimental remote branches. Original Windows tree dirty;
original host not reachable; neither is eligible for cleanup.

Integrator: fetch current main and this exact source, verify no target drift,
prepare no-ff merge, copy PROPOSED_MAIN_HANDOFF.md to .agents/HANDOFF.md,
record source/parent and merged task states, rerun final-tree checks, then push
main normally and verify source reachability. Only afterward publish and verify
an annotated tag for exact lesson tip and remove that head with tip protection.
Remove this task's temporary remote head only after main contains it.

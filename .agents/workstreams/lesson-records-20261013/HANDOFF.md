# Lesson records — integrated 2026-12-09

Revalidated exact source 816bcb1b802b4145f024ffc1509dcbbc952f24fb against
main 23ec33d7: original scoped verifier, seven regression tests and 29-Skill
structure passed. Integrated through repository-governance-20261209.
The two lesson metadata supplements preserve all prior decisions; no runtime,
quality or device acceptance was promoted.

NETWORK_CHECK.json, PUBLICATION_RECOVERY.json, REPLAY_RECEIPT.json and the
other original receipts remain unchanged. The earlier failed publication and
CA diagnostics are historical evidence, not current blockers.

Retention now follows docs/REPOSITORY_GOVERNANCE_20261209.md: after main push
and exact-source reachability, retain annotated archive tag before retiring
the head. Re-run the historical scope verifier only at the retained source;
run the content regression tests on current main.

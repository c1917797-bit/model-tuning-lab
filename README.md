# Historical references, 2026-12-18

This tree is a recovery index. Its parents preserve the archived histories.
Use scripts/restore_archive.py from main for local verification and recovery.
In refs.json each key is an original ref. The commit field is the exact
checkout point. For annotated tags, tag_b64 contains the original Git tag
object body. Decode it and hash as type tag to recover the original oid.
No experimental result is promoted by archival.

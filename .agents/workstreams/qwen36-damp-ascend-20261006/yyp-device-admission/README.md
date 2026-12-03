# yyp device admission

MAIN uses the existing physical 2–5 group and single-card owners through
`main_admit.py`. The two original owner scripts retain cleanup, process
ownership, device checks and run evidence. The admission wrapper adds one
TP4 reservation, plus exclusivity per physical card. A waiting TP4 has
priority. Optional backfill admits only distinct free cards whose declared
budget plus setup and cleanup fits before the fixed cutoff.

The target stores a private configuration outside Git. It pins the
`window`, `tp4_owner` and `single_owner`, each as a JSON object with absolute
`path` and `sha256`. It also binds `native_group_lock` to the original shared
lock and `scheduler_state` to a directory private to the lease owner. The
window must match the running boot, user ID, physical cards and boottime
cutoff. The TP4 launcher establishes its admitted visibility mapping.

```text
python3 -B main_admit.py --config CONFIG single STAGE 2 MAX_SECONDS -- COMMAND
python3 -B main_admit.py --config CONFIG --wait-seconds 300 tp4 STAGE -- COMMAND
python3 -B verify_concurrent_backfill_offline.py
```

All new dispatches use the wrapper when TP4 priority is required. Existing
legacy owners can drain using the shared locks they already hold. Each
admission, refusal and native exit has a unique receipt. A canceled waiting
request releases its reservation. An abandoned marker is stale after the
reservation lock is released.

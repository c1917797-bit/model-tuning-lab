"""Compare prefill histories at a real, audited full-decode placement.

No token values or prompt hashes are emitted. Observations do not assign
causality to a particular kernel or to a difference in scheduling.
"""
from collections import Counter
import json
from pathlib import Path
import sys
import audit_layout as audit
from q64_audit import check, digest


def histories(rows, key, length):
    trace = []
    for frame in rows:
        offset = 0
        total = sum(r[2] for r in frame)
        for slot, (k, start, count, draft) in enumerate(frame):
            if k == key and start < length:
                check(not draft and start+count<=length, "prefill overlap")
                trace.append((start, count, offset, total, slot, len(frame)))
            offset += count
    check(trace and trace[-1][0]+trace[-1][1]==length and
          all(l[0]+l[1]==r[0] for l,r in zip(trace,trace[1:])), "incomplete prefill")
    return trace


def analyze(a,b,length,keys):
    check(len(keys)==32 and len(set(keys))==32 and a["after"]==b["after"]==sorted(keys),
          "membership or stable slots")
    result = Counter()
    groups = {}
    for i,k in enumerate(keys):
        diff = audit.observed.fc.first_diff(a["rows"][i+2]["ids"], b["rows"][i+2]["ids"])
        left,right = [histories(arm["layout"],k,length) for arm in (a,b)]
        start = [arm["first_placed"][i] for arm in (a,b)]
        label = "exact"
        if diff is not None:
            e,f = [arm["events"][i+2][diff-1] for arm in (a,b)]
            label = ("early" if diff<max(start) else "full" if e.width==f.width==32 else "tail")
        item = groups.setdefault(label,Counter())
        for bucket in (result,item):
            bucket["requests"] += 1
            bucket["same_splits"] += [t[:2] for t in left]==[t[:2] for t in right]
            bucket["same_prefill_local_geometry"] += left==right
            bucket["same_prefill_final_offset"] += left[-1][2:4]==right[-1][2:4]
            bucket["same_output_index_at_placement"] += start[0]==start[1]
            if diff is not None:
                bucket["same_slot_at_cut"] += e.slot==f.slot
                bucket["same_batch_width_at_cut"] += e.width==f.width
                bucket["same_batch_rows_at_cut"] += e.rows==f.rows
                bucket["same_sampler_step_at_cut"] += e.step==f.step
                bucket["same_local_position_at_cut"] += (e.slot,e.width,e.rows,e.start,e.offset,e.length)==(
                                                           f.slot,f.width,f.rows,f.start,f.offset,f.length)
                bucket["same_nonempty_draft_at_cut"] += e.draft is not None and e.draft==f.draft
    return dict(all=result,by_outcome=groups,formal_performance=False,causal_attribution=False)


if __name__=="__main__":
    helpers,left,right,receipt = map(Path,sys.argv[1:])
    ctx = audit.entry.setup(helpers,32768,None)
    a = audit.audit(ctx,left,"Aobs")
    b = audit.audit(ctx,right,"Bobs")
    bound = json.loads(receipt.read_bytes())
    # Counter keys representing residues serialize as strings in JSON.
    expected = dict(Aobs=a["summary"],Bobs=b["summary"],comparison=audit.compare(a,b,True))
    check(json.loads(json.dumps(expected,allow_nan=False))=={k:bound[k] for k in expected},
          "prior audit")
    keys = [audit.token_hash(x) for x in ctx.prompts[2:]]
    print(json.dumps(dict(receipt_sha256=digest(receipt),**analyze(a,b,32768,keys)),sort_keys=True))

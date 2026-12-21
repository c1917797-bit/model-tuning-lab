"""Step 823, layer 19 live FIA inputs. Only the original model result is used.

Run under MAIN beside repeat26.py. Use plan/run/audit A --helpers …
--workspace … and --owner … for audit. No free-schedule or timing credit.
"""
import json
import math
import repeat26 as r
from repeat26 import HERE,t,w,digest,private,check,review,d

PINS={"repeat26.py":"a7f9730dee3c81b3f0d17c277c3971927799194c18b6d0be3c22f4f1f6b1d335",
      "fia27_probe.py":"b9c19465722dfeee2aa60777f2960ee6c41005c5c89d2847d431e661ae214fb6"}


def render(prompt):
    for k,h in PINS.items():
        check(digest(HERE/k)==h,"input probe source drift "+k)
    original=r.render(prompt)
    body=w.free21.patch(original,w.sha(original),[
        ('    report["score_calls"]=[]','    report["score_calls"]=[]\n    seen27=_Read27(t,report)'),
        ('        def fia(*args,**kwargs):\n            result=op(*args,**kwargs)',
         '        def fia(*args,**kwargs):\n'
         '            observe=(layer==19 and _thread26()==thread and not t.npu.is_current_stream_capturing())\n'
         '            if observe:\n'
         '                seen27.capture(kwargs,initial=True)\n'
         '            result=op(*args,**kwargs)'),
        ('cells.append(_fia_controls26(t,op,kwargs,result,layer))',
         'cells.append(_fia_controls26(t,seen27.wrap(op) if observe else op,kwargs,result,layer))'),
        ('            report["score_calls"]=[_fia_audit26(t,x) for x in cells]',
         '            report["score_calls"]=[_fia_audit26(t,x) for x in cells]\n'
         '            seen27.finish(cells)')])
    body+=b"\n"+w.blob(HERE/"fia27_probe.py")
    compile(body,"<tw_observe.fia27>","exec")
    return body


def setup(helpers,workspace):
    a,control,p=private(r.setup,render=render)(helpers,workspace)
    for ctx in (a,p):
        ctx.binding.update(fia27_sources=PINS,fia27_layer=19,fia27_snapshots=7)
    return a,control,p


expected=private(t.expected,__file__=__file__)


def reference(ref,stable):
    if ref is None:
        return None
    check(stable and set(ref)=={"full","single"} and
          len(ref["full"])==6 and len(ref["single"])==2,"reference scope")
    for x in ref["full"]+ref["single"]:
        check(set(x)=={"max_abs","rmse"} and all(
              len(m)==2 and all(len(row)==6 and all(type(z) in (float,int) and math.isfinite(z)
                  and z>=0 for z in row) for row in m) for m in x.values()),"reference errors")
    return {k:[max(x["max_abs"][i]) for x in ref["full"]+ref["single"]]
            for i,k in enumerate(("target","draft"))}


def inspect(point,item,lengths):
    check((point["layer"],point["slot"],point["row"],point["logical_kv_tokens"])==(19,11,22,33247)
          and item["layer"]==19 and point["events"]==7,"score scope")
    data=point["snapshots"]
    streams=point["same_stream"]
    check(len(streams)==len(data)==7 and all(type(x) is bool for x in streams)
          and streams[0] and not data[0]["reference_changes"],"boundaries")
    fields=("query","query_pair","block_table","target_blocks","mask")
    sections=("prompt","decode","target","draft")
    for frame in data:
        meta=frame["meta"]
        check(meta["input_layout"]=="TND" and meta["sparse_mode"]==3 and
              meta["num_heads"]==6 and meta["num_key_value_heads"]==1 and
              meta["actual_seq_lengths"]==list(range(2,25,2))+[25] and
              meta["actual_seq_lengths_kv"]==lengths and len(lengths)==13 and lengths[11]==33247
              and meta["block_size"] in (64,128,256,512) and
              math.isfinite(meta["scale"]),"input geometry")
        check(all(review.valid(frame[k]) for k in fields) and all(
              set(frame[k])==set(sections) and all(map(review.valid,frame[k].values()))
              for k in ("key","value")) and
              set(frame["reference_changes"])<=set(("query","key","value","block_table","atten_mask")),
              "input receipt")
    def changed(x,y):
        return ([k for k in fields+("meta",) if x[k]!=y[k]]+
                [k+"."+s for k in ("key","value") for s in sections if x[k][s]!=y[k][s]])
    drift=[changed(x,y) for x,y in zip(data,data[1:])]
    refs=[x["reference_changes"] for x in data]
    pairs=point["output_pairs"]
    check(len(pairs)==6 and all(map(review.valid,pairs)) and pairs[0]==item["target_pair"]
          and all((pairs[i+1]!=pairs[0])==bool(sum(row["target"])+sum(row["draft"]))
                  for i,row in enumerate(item["repeats"])),"output receipt")
    stable=not any(drift)
    tail_match=item["query"]==data[-1]["query_pair"]
    return dict(boundary_changes=drift,reference_changes=refs,same_stream=streams,
                query_after_single_matches=tail_match,stable_data=stable,
                stable_observed_inputs=stable and not any(refs) and all(streams) and tail_match,
                full_distinct=len(set(item["full"])),pair_distinct=len(set(pairs)),
                single_distinct=len(set(item["single"])),
                repeat_target=[sum(row["target"]) for row in item["repeats"]],
                repeat_draft=[sum(row["draft"]) for row in item["repeats"]],
                max_abs_by_call=reference(point["reference"],stable))


def fetch(ctx,owner,arm,rows):
    point,projections=r.fetch(ctx,owner,arm,rows)
    point["fia27_complete"]=False
    point["fia27_stable"]=False
    if not point["repeat_complete"]:
        return point,projections
    all_stable=True
    for rank,record in enumerate(point["ranks"]):
        path=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"/f"sample-{rank}.jsonl"
        raw=w.blob(path)
        check(w.sha(raw)==arm["summary"]["trace_sha256"][path.name],"input receipt")
        frame=json.loads(raw.splitlines()[d.STEP])
        report=frame["dispatch26"]
        item,=[c for c in report["score_calls"] if c["layer"]==19]
        result=inspect(report["fia27"],item,[x[1]+x[2] for x in frame["rows"]])
        record["fia27"]=result
        all_stable=(all_stable and result["stable_observed_inputs"] and
                    result["full_distinct"]==result["single_distinct"]==1)
    point["fia27_complete"]=True
    point["fia27_stable"]=all_stable
    return point,projections


def audit(opt,a,control,p):
    doc=private(r.audit,expected=expected,fetch=fetch)(opt,a,control,p)
    doc["input_observation_complete"]=all(x["fia27_complete"] for x in doc["dispatch"].values())
    doc["observed_layer19_stable"]=all(x["fia27_stable"] for x in doc["dispatch"].values())
    doc["repeat26_replay_exact"]=doc["replay_exact"]
    doc["replay_exact"]=doc["replay_exact"] and doc["input_observation_complete"] and doc["observed_layer19_stable"]
    doc["causal_attribution"]=False
    doc["scope"]="Layer 19 only. All Q, active block indices, mask, slot 11 logical KV. No claim for other slots' KV."
    return doc


if __name__=="__main__":
    private(t.main,__file__=__file__,setup=setup,expected=expected,audit=audit)()

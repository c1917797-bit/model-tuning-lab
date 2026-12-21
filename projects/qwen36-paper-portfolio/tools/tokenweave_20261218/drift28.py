"""Native repeat26 control with three read-only score input snapshots per layer.

Use only via MAIN: drift28.py plan|run|audit A --helpers ... --workspace ...
Audit also requires --owner. Never use as a free run or as performance evidence.
"""
from hashlib import sha256
import json
import math
import repeat26 as r
from repeat26 import HERE,t,w,digest,private,check,review,d

PINS={"repeat26.py":"a7f9730dee3c81b3f0d17c277c3971927799194c18b6d0be3c22f4f1f6b1d335",
      "fia27_probe.py":"b9c19465722dfeee2aa60777f2960ee6c41005c5c89d2847d431e661ae214fb6",
      "drift28_probe.py":"ca5cc017ee36dd46d7e13d261843c0e05dd9db1752a14bc6295f8294408d9341"}
LAYERS=list(range(3,64,4))
FULL=[23,35]
FIELDS=("query","key","value","block_table","atten_mask","positions")


def render(prompt):
    for k,h in PINS.items():
        check(digest(HERE/k)==h,"input probe source drift "+k)
    original=r.render(prompt)
    body=w.free21.patch(original,w.sha(original),[
        ("probe=_attach_fx26(stack,report,thread,torch,self)",
         "probe=_attach_fx26(stack,report,thread,torch,self,pos)"),
        ("def _attach_fx26(stack,report,thread,t,runner):\n    from tw_capture import sha,View",
         "def _attach_fx26(stack,report,thread,t,runner,positions28):\n    from tw_capture import sha,View"),
        ('    report["score_calls"]=[]','    report["score_calls"]=[]\n    groups28=[]'),
        ('        def fia(*args,**kwargs):\n            result=op(*args,**kwargs)',
         '        def fia(*args,**kwargs):\n'
         '            if _thread26()!=thread or t.npu.is_current_stream_capturing():\n'
         '                return op(*args,**kwargs)\n'
         '            seen28=_Read28(t,report,layer,positions28)\n'
         '            seen28.capture(kwargs,initial=True)\n'
         '            result=op(*args,**kwargs)'),
        ('cells.append(_fia_controls26(t,op,kwargs,result,layer))',
         'cells.append(_fia_controls26(t,seen28.wrap(op),kwargs,result,layer))\n'
         '                    groups28.append(seen28)'),
        ('            report["score_calls"]=[_fia_audit26(t,x) for x in cells]',
         '            report["score_calls"]=[_fia_audit26(t,x) for x in cells]\n'
         '            report["drift28"]=[g.finish(c) for g,c in zip(groups28,cells)]')])
    helper=w.blob(HERE/"fia27_probe.py").split(b"def _describe27(")[0]
    helper=w.free21.patch(helper,w.sha(helper),[
        ("def _snapshot27(t,kw):","def _snapshot28(t,kw,full):"),
        ("    data=dict(block_table=table,query=q.detach().clone(),",
         "    start=0 if full else (len(ids)-2)*p\n"
         "    meta.update(kv_start=start,mask_rows=2048 if full else 2)\n"
         "    if not full:\n"
         "        ids=ids[-2:]\n"
         "        m=m[:2]\n"
         "    data=dict(block_table=table,query=q.detach().clone(),"),
        ('_logical27(t,kw["key"],ids,p),','_logical27(t,kw["key"],ids,p)[:33247-start],'),
        ('_logical27(t,kw["value"],ids,p),','_logical27(t,kw["value"],ids,p)[:33247-start],')])
    body+=b"\n"+helper+b"\n"+w.blob(HERE/"drift28_probe.py")
    compile(body,"<tw_observe.drift28>","exec")
    return body


def setup(helpers,workspace):
    a,control,p=private(r.setup,render=render)(helpers,workspace)
    for ctx in (a,p):
        ctx.binding.update(drift28_sources=PINS,drift28_layers=LAYERS,
                           drift28_full=FULL,drift28_snapshots=3,drift28_tail_pages=2)
    return a,control,p


expected=private(t.expected,__file__=__file__)


def position_digest(positions):
    return sha256(json.dumps(positions,separators=(",",":")).encode()).hexdigest()


def inspect(point,item,lengths,positions):
    layer=item["layer"]
    check(layer in LAYERS and (point["layer"],point["slot"],point["row"],point["logical_kv_tokens"])==
          (layer,11,22,33247) and point["events"]==3,"score scope")
    stream=point["same_stream"]
    frames=point["snapshots"]
    check(len(frames)==len(stream)==3 and all(type(x) is bool for x in stream)
          and stream[0] and not frames[0]["reference_changes"],"boundaries")
    fields=("query","query_pair","block_table","target_blocks","mask","positions")
    sections=("prefix","target","draft")
    for frame in frames:
        meta=frame["meta"]
        p=meta["block_size"]
        check(meta["input_layout"]=="TND" and meta["sparse_mode"]==3 and
              meta["num_heads"]==6 and meta["num_key_value_heads"]==1 and
              meta["actual_seq_lengths"]==list(range(2,25,2))+[25] and
              meta["actual_seq_lengths_kv"]==lengths and len(lengths)==13 and lengths[11]==33247
              and min(lengths)>=32768 and max(lengths)<=33280 and
              type(p) is int and p in (64,128,256,512) and math.isfinite(meta["scale"]) and
              meta["kv_start"]==(0 if layer in FULL else ((33247+p-1)//p-2)*p)
              and meta["mask_rows"]==(2048 if layer in FULL else 2),"input geometry")
        check(all(review.valid(frame[k]) for k in fields) and all(
              set(frame[k])==set(sections) and all(map(review.valid,frame[k].values()))
              for k in ("key","value")) and
              set(frame["reference_changes"])<=set(FIELDS),"input receipt")
        versions=frame["versions"]
        check(set(versions)==set(FIELDS) and
              all(v is None or type(v) is int and v>=0 for v in versions.values()),"versions")
    def changed(x,y):
        return ([k for k in fields+("meta",) if x[k]!=y[k]]+
                [k+"."+s for k in ("key","value") for s in sections if x[k][s]!=y[k][s]])
    drift=[changed(x,y) for x,y in zip(frames,frames[1:])]
    refs=[x["reference_changes"] for x in frames]
    versions=[x["versions"] for x in frames]
    version_changes=[[k for k in FIELDS if a[k]!=b[k]] for a,b in zip(versions,versions[1:])]
    unavailable=[k for k in FIELDS if any(x[k] is None for x in versions)]
    pairs=point["output_pairs"]
    check(len(pairs)==6 and all(map(review.valid,pairs)) and pairs[0]==item["target_pair"]
          and all((pairs[i+1]!=pairs[0])==bool(sum(row["target"])+sum(row["draft"]))
                  for i,row in enumerate(item["repeats"])),"output receipt")
    matches=[x["positions"]==position_digest(positions) for x in frames]
    tail=item["query"]==frames[-1]["query_pair"]
    stable=all(stream) and not any(refs) and not any(drift) and not any(version_changes) and all(matches) and tail
    return dict(layer=layer,full_slot11_kv=layer in FULL,kv_start=frames[0]["meta"]["kv_start"],
                sampled_inputs_stable=stable,positions_match=matches,same_stream=stream,
                reference_changes=refs,version_changes=version_changes,version_unavailable=unavailable,
                value_changes=drift,query_after_single_matches=tail,
                full_distinct=len(set(item["full"])),pair_distinct=len(set(pairs)),
                single_distinct=len(set(item["single"])),
                first_repeat_delta=item["repeats"][0],
                repeat_delta=[x["total"] for x in item["repeats"]])


def fetch(ctx,owner,arm,rows):
    point,projections=r.fetch(ctx,owner,arm,rows)
    point.update(drift28_complete=False,drift28_stable=False)
    if not point["repeat_complete"]:
        return point,projections
    all_stable=True
    for rank,record in enumerate(point["ranks"]):
        path=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"/f"sample-{rank}.jsonl"
        raw=w.blob(path)
        check(w.sha(raw)==arm["summary"]["trace_sha256"][path.name],"input receipt")
        frame=json.loads(raw.splitlines()[d.STEP])
        report=frame["dispatch26"]
        observations=report["drift28"]
        check([x["layer"] for x in observations]==LAYERS and record["device_positions_match"],
              "score calls or positions")
        results=[inspect(z,it,[x[1]+x[2] for x in frame["rows"]],report["device"]["positions"])
                 for z,it in zip(observations,report["score_calls"])]
        record["drift28"]=results
        all_stable=all_stable and all(x["sampled_inputs_stable"] and
                   x["full_distinct"]==x["single_distinct"]==1 for x in results)
    point.update(drift28_complete=True,drift28_stable=all_stable)
    return point,projections


def audit(opt,a,control,p):
    doc=private(r.audit,expected=expected,fetch=fetch)(opt,a,control,p)
    doc["input_observation_complete"]=all(x["drift28_complete"] for x in doc["dispatch"].values())
    doc["sampled_stable_and_repeatable"]=all(x["drift28_stable"] for x in doc["dispatch"].values())
    doc["repeat26_replay_exact"]=doc["replay_exact"]
    doc["replay_exact"]=doc["replay_exact"] and doc["input_observation_complete"] and doc["sampled_stable_and_repeatable"]
    doc["causal_attribution"]=False
    doc["scope"]=("Original, first replay pre/post. All Q, positions, active page IDs. "
                  "Full logical slot 11 KV and mask only on layers 23 and 35. Other layers use "
                  "last two active pages of slot 11 and first two mask rows. Missing inference "
                  "version counters are unknown. No other-slot KV or timing inference.")
    return doc


if __name__=="__main__":
    private(t.main,__file__=__file__,setup=setup,expected=expected,audit=audit)()

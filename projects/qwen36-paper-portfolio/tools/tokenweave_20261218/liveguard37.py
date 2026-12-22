"""Q32 ordered C with eager model-only FIA repetition. No timing credit.

Use the frozen same-schedule native R and R2. Never supply reference values to
the selection. Keep raw replica disagreement separate from output acceptance.
"""
import json
from pathlib import Path
import re
import sys

import split29 as split
import workspace29 as parent
from split29 import check, digest, private

PINS={"workspace29.py":"17bc20aaccd3d99abcd550830008b43e10aee389e8525c943a2e9b673074eee6",
      "fia37.py":"219037bc4ef32b0d68bd6c5395b59a8919bfb3034d81e3e994494e0770c3117f",
      "split29.py":"b8d3e924e70ec40a9e343e942a86f32e691f1ccba36b1900d660452afdd4e9f2",
      "repeat26.py":"a7f9730dee3c81b3f0d17c277c3971927799194c18b6d0be3c22f4f1f6b1d335"}
HERE=Path(__file__).resolve().parent

# Replace ONLY the workspace experiment's explicit workspace branch. Reuse
# its eager, non-draft, non-prefill checks and the original adapter function.
SCORES=r'''
    op=tn.npu_fused_infer_attention_score
    first=op(**kw)
    second=op(**kw)
    third=op(**kw)
    calls=(first,second,third)
    _check21(all(len(z)==2 and (z[1] is None or t.is_tensor(z[1]) and z[1].numel()<=1)
                 for z in calls),"unexpected score auxiliary")
    a,b,c=[z[0] for z in calls]
    candidate,flags=_select37(t,a,b,c)
    # Reject all-different scores. Pass through the untouched first native
    # value in this case and record a mandatory failure in the sampler.
    y=t.where(flags[3],candidate,a)
    xs=[a,b,c,y]
    ptrs={x.untyped_storage().data_ptr() for x in xs}
    _check21(len(ptrs)==4 and 0 not in ptrs and
             not ptrs.intersection(x.untyped_storage().data_ptr() for x in (q,k,v,table,mask)) and
             all(x.device==q.device and x.shape==q.shape and x.dtype==q.dtype for x in xs) and
             flags.shape==(4,) and flags.device==q.device and flags.dtype==t.bool and
             t.npu.current_stream()==stream and not t.npu.is_current_stream_capturing(),
             "guard outputs or stream")
    # Keep only new score tensors, not the live inputs or generation state.
    record["calls"].append((layer,[a,b,c,y.detach().clone()],flags))
    return y,first[1]


def _collect37(t,record):
    # Sampler-side diagnostic readback only, after the model has consumed y.
    if record is None:
        return None
    samples=record.pop("calls")
    _check21(len(samples)==16,"all full attention calls")
    flags=t.stack([v for _,_,v in samples]).detach().cpu().tolist()
    record["calls"]=[]
    for (layer,xs,_),bits in zip(samples,flags):
        scores=t.stack(xs).detach().cpu().contiguous()
        values=scores.view(t.int16)
        hashes=[sha256(z.numpy()).hexdigest() for z in values]
        deltas=[(values[i]!=values[j]).sum((-2,-1)).tolist()
                for i,j in ((0,1),(0,2),(1,2),(0,3))]
        mask=sum(int(x)<<i for i,x in enumerate(bits))
        record["calls"].append(dict(layer=layer,flags=mask,digests=hashes,finite=bool(t.isfinite(scores).all()),
                                    diffs=deltas,score_calls=3,same_stream=True))
    return record
'''


def render(obs):
    for name,pin in PINS.items():
        check(digest(HERE/name)==pin,"source drift "+name)
    check(Path(parent.__file__).resolve()==HERE/"workspace29.py" and
          Path(split.__file__).resolve()==HERE/"split29.py","local adapter")
    site=parent.render(obs)
    begin=site.index(b"    # The query helper sizes workspace")
    end=site.index(b"def _bind_ws29(",begin)
    src=parent.w.blob(HERE/"fia37.py")
    select=src[src.index(b"def select("):src.index(b"def submit(")].decode()
    check(select.count("def select(")==1 and site[begin:end].count(
          b"npu_fused_infer_attention_score.out(")==1,"guard binding")
    body=parent.w.free21.patch(site,parent.w.sha(site),[
        (site[begin:end].decode(),SCORES+"\n\n"+select.replace("def select(","def _select37(")),
        ("workspace29=_take_ws29()", "guard37=_collect37(torch,_take_ws29())")])
    check(body.count(b"=op(**kw)")==3 and b"npu_fused_infer_attention_score.out(" not in body
          and b"get_max_workspace" not in body and b"def _select37(" in body,"three FIA calls")
    compile(body,"<tw_observe.liveguard37>","exec")
    return body


def inspect_call(row):
    """Check all four digests and independent AB/AC/BC/A-out word counts."""
    hashes=row["digests"]
    check(isinstance(hashes,list) and len(hashes)==4 and
          all(re.fullmatch(r"[a-f0-9]{64}",v) for v in hashes) and
          type(row["score_calls"]) is int and row["score_calls"]==3 and
          row["same_stream"] is True and type(row["finite"]) is bool,"call record")
    a,b,c,y=hashes
    same=(a==b)+2*(a==c)+4*(b==c)
    check(type(row["flags"]) is int and row["flags"]==same+8*bool(same)
          and y==(b if same==4 else a),"agreement or selected digest")
    diffs=row["diffs"]
    check(len(diffs)==4,"delta coverage")
    for d,(i,j) in zip(diffs,((0,1),(0,2),(1,2),(0,3))):
        check(len(d)==25 and all(type(v) is int and 0<=v<=1536 for v in d) and
              (hashes[i]==hashes[j])==(not any(d)),"digest and row delta")
    ab,ac,bc,ay=diffs
    check((a==y or ay==ab) and (a!=b or ac==bc) and
          (a!=c or ab==bc) and (b!=c or ab==ac) and
          all(2*max(vals)<=sum(vals) for vals in zip(ab,ac,bc)), "inconsistent pair counts")
    return dict(layer=row["layer"],disagreed=same!=7,rejected=not same,
                replaced=y!=a,finite=row["finite"],flags=row["flags"],
                changed_words=sum(ay),changed_slot11=sum(ay[22:24]),
                changed_rows=[i for i,n in enumerate(ay) if n],
                pair_counts=[sum(d) for d in diffs[:3]])


def audit_frame(frame):
    rows=frame["rows"]
    eligible=(len(rows)==13 and all(start>=32768 for _,start,_,_ in rows)
              and [x[2:] for x in rows]==[[2,1]]*12+[[1,0]])
    item=frame["guard37"]
    check(item is None or eligible,"unexpected guard")
    if item is None:
        return eligible,None
    check((item["layout"],item["page"],item["q"])==("TND",128,parent.QLENS)
          and item["kv"]==[start+n for _,start,n,_ in rows] and item["mode"]=="NONE"
          and item["capturing"] is False and item["draft"] is False,"guard layout")
    check([x["layer"] for x in item["calls"]]==parent.LAYERS,"guard layer coverage")
    return True,[inspect_call(x) for x in item["calls"]]


def extract(ctx,owner,arm,rows):
    check(ctx.arm=="C" and ctx.length==32768 and len(rows)==512 and
          all(v["position"]==j for j,v in enumerate(rows,1)) and
          parent.d.OBS.fc.KEYS[22]=="request-20" and
          ctx.prompt==parent.d.OBS.token_hash(ctx.prompts[22]),"Q32 target")
    root=owner/"Bobs"/"q38_observe"
    source=ctx.rendered["tw_observe.py"]
    ranks=[]
    changes=[]
    pids=set()
    for rank in range(4):
        path=root/f"sample-{rank}.jsonl"
        pin=arm["summary"]["trace_sha256"][path.name]
        raw=parent.w.blob(path)
        check(parent.w.sha(raw)==pin,"worker receipt")
        head,*frames=[json.loads(line) for line in raw.splitlines()]
        check(head["rank"]==head["logical"]==rank and head["physical"]==rank+2 and
              head["source"]==source and head["length"]==32768 and
              len(frames)==len(arm["layout"]),"worker identity")
        pids.add(head["pid"])
        expected=[]
        hits=[]
        for i,frame in enumerate(frames,1):
            check((frame["step"],frame["rank"])==(i,rank) and
                  frame["rows"]==arm["layout"][i-1],"rank layout")
            eligible,calls=audit_frame(frame)
            if eligible:
                expected.append(i)
            if calls is None:
                continue
            hits.append(i)
            for cell in calls:
                if cell["disagreed"] or not cell["finite"]:
                    changes.append(dict(cell,rank=rank,physical=rank+2,step=i))
        ranks.append(dict(rank=rank,physical=rank+2,sampler_sha256=pin,steps=hits,
                          eligible=expected,score_calls=len(hits)*len(parent.LAYERS)*3))
    check(len(pids)==4,"duplicate sampler")
    hit_count=sum(len(r["steps"]) for r in ranks)
    target=rows[505]
    focus=bool((target["step"],target["slot"],target["flat"])==(824,11,22) and
               len(arm["layout"])>=824 and 824 in ranks[0]["eligible"] and
               arm["layout"][823][11]==[ctx.prompt,33272,2,1])
    complete=focus and all(824 in r["steps"] and r["steps"]==r["eligible"] for r in ranks)
    return dict(complete=complete,target_placement=focus,ranks=ranks,
                layer_calls=hit_count*len(parent.LAYERS),score_calls=sum(r["score_calls"] for r in ranks),
                changes=changes,raw_disagreements=sum(v["disagreed"] for v in changes),
                replacements=sum(v["replaced"] for v in changes),
                rejections=sum(v["rejected"] for v in changes),
                nonfinite=sum(not v["finite"] for v in changes),
                source=source,mode="eager",timing_credit=False,formal=False,fix_proven=False)


def checked(job,owner):
    check(job.side=="C" and job.role=="Bobs" and job.weave and not job.packed,"C only")
    result=split.audit(job,owner)
    probe=result["extra"]["probe"]
    result["model_ordered_exact"]=result["ordered_exact"]
    valid=probe["complete"] and not probe["rejections"] and not probe["nonfinite"]
    result["candidate_ordered_exact"]=bool(result["ordered_exact"] and valid)
    result["raw_replays_exact"]=bool(valid and not probe["raw_disagreements"])
    result["ordered_exact"]=bool(result["candidate_ordered_exact"] and result["raw_replays_exact"])
    result["native_controls"]={key:dict(owner=name,sha256=split.RECEIPTS[name])
                               for key,name in (("R",split.R),("R2",split.R2))}
    result["limitations"]=("Controlled input order. Hidden and logits for request-20 only. "
                           "Replica differences are retained even when the guarded result "
                           "passes the same-schedule comparisons. Not a free run or timing.")
    return result


if __name__=="__main__":
    check(sys.argv[2:3]==["C"],"only combo C")
    private(split.main,audit=checked)(sys.modules[__name__])

"""Q32 free diagnostic. Apply to Bobs only, after q32free27.render(prompt).

python3 -B lse52.py preflight     # CPU render and source pins only
Read extract(ctx, owner, view.arm, view.focus) after free42.observed.
The original Aobs, HTTP/Event comparison and numerical gates stay independent.
"""
import json
from pathlib import Path
import sys

import dispatch26
import repeat26
import workspace29 as parent
from workspace29 import check, LAYERS, QLENS, w

PINS = {"workspace29.py": "17bc20aaccd3d99abcd550830008b43e10aee389e8525c943a2e9b673074eee6",
        "repeat26.py": "a7f9730dee3c81b3f0d17c277c3971927799194c18b6d0be3c22f4f1f6b1d335",
        "dispatch26.py": "e90b824f6edda31cb2b4d2d4ebe929746c9a3bfc981f11330393f3c37a96cf9d"}

# Keep the original argument list, tensor views, table and slot order. Use the
# same functional API as S51, never .out, a reference score or a retry.
SCORE = r'''
    _check21(not t.npu.is_current_stream_capturing(),"LSE capture")
    score,lse=tn.npu_fused_infer_attention_score(**kw,softmax_lse_flag=True)
    _check21(t.is_tensor(score) and score.shape==q.shape and score.dtype==q.dtype
             and t.is_tensor(lse) and tuple(lse.shape)==(25,6,1) and lse.dtype==t.float32
             and score.device==lse.device==q.device and t.npu.current_stream()==stream,
             "LSE or score ABI")
    ptrs={x.untyped_storage().data_ptr() for x in (score,lse)}
    _check21(len(ptrs)==2 and 0 not in ptrs and
             ptrs.isdisjoint(x.untyped_storage().data_ptr() for x in (q,k,v,table,mask)),
             "aliased FIA output")
    record["calls"].append((layer,score,lse))
    # The pinned 0.30 adapter/caller consumes result[0] only (phase31).
    # Preserve the pair but never expose the new active LSE to the model.
    return score,None


def _collect52(t,record):
    if record is None:
        return None
    # Read only after the native sampler has returned. No device read, selection
    # or replay on the score path. Never serialize score tensors or LSE values.
    calls=record.pop("calls")
    _check21(len(calls)==16,"incomplete LSE receipt")
    def finite(k):
        x=t.stack([c[k] for c in calls]).detach().cpu()
        return t.isfinite(x).flatten(1).all(1).tolist()
    record["calls"]=[dict(layer=c[0],score_calls=1,same_stream=True,softmax_lse_flag=True,
                          lse_shape=list(c[2].shape),lse_dtype=str(c[2].dtype),
                          score_finite=a,lse_finite=b)
                     for c,a,b in zip(calls,finite(1),finite(2))]
    return record


'''

SCOPE = '''    if any(int(b.num_prompt_tokens[i])!=32768 or not 32768<=v<32768+511
           for i,v in enumerate(starts)):
        return None
    spec=getattr(runner,"speculative_config",None)
    if spec is None:
        spec=getattr(getattr(runner,"vllm_config",None),"speculative_config",None)
    if (getattr(spec,"num_speculative_tokens",None)!=1 or
            getattr(spec,"method",None) not in ("mtp","qwen3_5_mtp")):
        return None
    return starts'''


def render(obs):
    for mod in (parent, repeat26, dispatch26):
        path = Path(mod.__file__).resolve()
        check(w.sha(w.blob(path)) == PINS[path.name], "source drift "+path.name)
    check(b"lse52=" not in obs and b"_STEPS26=()" in obs, "need free Q32 observer")
    site = parent.render(obs)
    begin = site.index(b"    # The query helper sizes workspace")
    end = site.index(b"def _bind_ws29(", begin)
    body = w.free21.patch(site, w.sha(site), [
        (site[begin:end].decode(), SCORE),
        ("    return starts\n", SCOPE+"\n"),
        ("workspace29=_take_ws29()", "lse52=_collect52(torch,_take_ws29())")])
    check(body.count(b"tn.npu_fused_infer_attention_score(")==1
          and body.count(b"softmax_lse_flag=True)")==1
          and b"get_max_workspace" not in body and b"attention_score.out(" not in body,
          "single functional FIA")
    return body


def audit_frame(frame):
    rows = frame["rows"]
    eligible = (len(rows)==13 and all(32768<=x[1]<32768+511 for x in rows)
                and [x[2:] for x in rows]==[[2,1]]*12+[[1,0]])
    item = frame["lse52"]
    if item is None:
        return eligible, None
    check(eligible and (item["layout"],item["page"],item["q"])==("TND",128,QLENS)
          and item["kv"]==[start+n for _,start,n,_ in rows] and item["mode"]=="NONE"
          and item["capturing"] is False and item["draft"] is False, "LSE placement")
    calls = item["calls"]
    check([x["layer"] for x in calls]==LAYERS and all(
        x["softmax_lse_flag"] is True and x["same_stream"] is True
        and type(x["score_calls"]) is int and x["score_calls"]==1
        and x["lse_shape"]==[25,6,1] and x["lse_dtype"]=="torch.float32"
        and type(x["score_finite"]) is bool and type(x["lse_finite"]) is bool
        for x in calls), "LSE ABI or layer coverage")
    return True, calls


def extract(ctx, owner, arm, rows):
    """Audit the original four worker receipts. No answer or layout enters render."""
    check(ctx.arm=="C" and ctx.length==32768 and len(rows)==512
          and all(v["position"]==j for j,v in enumerate(rows,1))
          and parent.d.OBS.fc.KEYS[22]=="request-20"
          and ctx.prompt==parent.d.OBS.token_hash(ctx.prompts[22]), "Bobs Q32 scope")
    source = ctx.rendered["tw_observe.py"]
    ranks, failures, pids = [], [], set()
    layout = arm["layout"]
    for rank in range(4):
        path = owner/"Bobs"/"q38_observe"/f"sample-{rank}.jsonl"
        raw = w.blob(path)
        pin = arm["summary"]["trace_sha256"][path.name]
        check(w.sha(raw)==pin, "worker receipt drift")
        head,*frames = [json.loads(line) for line in raw.splitlines()]
        check(head["rank"]==head["logical"]==rank and head["physical"]==rank+2 and
              head["source"]==source and head["length"]==32768 and
              len(frames)==len(layout)>0, "LSE worker identity")
        pids.add(head["pid"])
        expected, hits = [], []
        for i,frame in enumerate(frames,1):
            check((frame["step"],frame["rank"])==(i,rank) and
                  frame["rows"]==layout[i-1], "LSE rank layout")
            eligible,calls = audit_frame(frame)
            if eligible:
                expected.append(i)
            if calls is None:
                continue
            hits.append(i)
            for call in calls:
                if not (call["score_finite"] and call["lse_finite"]):
                    failures.append(dict(rank=rank,step=i,layer=call["layer"],
                                         score=call["score_finite"],lse=call["lse_finite"]))
        ranks.append(dict(rank=rank,physical=rank+2,sampler_sha256=pin,steps=hits,
                          score_calls=len(hits)*len(LAYERS)))
    check(len(pids)==4, "duplicate worker")
    common = [step for step in expected if all(step in r["steps"] for r in ranks)]
    focus = {}
    for pos in (495,506):
        r = rows[pos-1]
        step,slot,flat = r["step"],r["slot"],r["flat"]
        check(1<=step<=len(layout) and 0<=slot<len(layout[step-1])
              and layout[step-1][slot][0]==ctx.prompt, "request-20 placement")
        focus[str(pos)] = dict(step=step,slot=slot,flat=flat,covered=step in common,
                               slot11_primary=step in common and slot==11 and flat==22)
    return dict(complete=bool(expected and common==expected and not failures),
                eligible=expected,steps=common,ranks=ranks,focus=focus,source=source,
                score_calls=sum(x["score_calls"] for x in ranks),nonfinite=failures,
                formal=False,numerical_gate_passed=False,timing_credit=False,fix_proven=False)


if __name__=="__main__":
    check(sys.argv[1:]==["preflight"], "render-only preflight")
    import q32free27 as q
    body = render(q.render("1"*64))
    print(json.dumps(dict(preflight="CPU render only",source_pins=PINS,
                          fixture_sha256=w.sha(body),formal=False,numerical_gate_passed=False)))

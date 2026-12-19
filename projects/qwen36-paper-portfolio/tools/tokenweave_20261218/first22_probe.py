"""Append a rank-0 first-emission probe to the unchanged Q64 observer.

render() returns a private site module. audit() accepts the arm root and the
existing audited observation, compare() consumes two audit results. Keep arm
records on host; the comparison carries no tensor or token identifiers.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import audit_observe as observed
from q64_audit import check, digest, read

OBSERVER="98c23b009a3acf48a10e667ee0edf218053981ca4433fdb11a9268f2a6b7310e"
RUNNER="7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e"
LENGTH=65536
SCHEMA="q38.first22.v1"
HERE=Path(__file__).resolve().parent


# Appended at module scope. No new dependency on the diagnostic checkout.
EXTRA=r'''
from contextvars import ContextVar as _Context22
import math as _math22

_original22=register
_runner22="@RUNNER@"
_length22=65536
_schema22="@SCHEMA@"


def _check22(ok,message):
    if not ok:
        raise RuntimeError("first22 "+message)


def _select22(runner,meta):
    b=runner.input_batch
    ids=list(b.req_ids)
    if not ids:
        return []
    q=runner.query_start_loc.np
    hits=[]
    for i,rid in enumerate(ids):
        start=int(b.num_computed_tokens_cpu[i])
        size=int(q[i+1]-q[i])
        if size>0 and start+size==_length22:
            prompt=getattr(runner.requests.get(rid),"prompt_token_ids",None)
            if prompt is not None and len(prompt)==_length22:
                hits.append((i,start,size,digest(prompt)))
    if not hits:
        return []
    # Only a final prefill chunk reaches the remainder, including device reads.
    counts=[int(c) for c in meta.num_draft_tokens] if meta is not None else [0]*len(ids)
    _check22(len(counts)==len(ids) and all(c in (0,1) for c in counts),"MTP1 counts")
    actual=(meta.bonus_logits_indices.detach().cpu().flatten().tolist()
            if meta is not None else list(range(len(ids))))
    _check22(len(actual)==len(ids),"bonus map")
    rows=[]
    for i,start,size,key in hits:
        k=i+sum(counts[:i])
        _check22(counts[i]==0 and actual[i]==k,"first-token row")
        rows.append(dict(prompt=key,slot=i,start=start,q=size,offset=int(q[i]),
                         flat=k,score_rows=len(ids)+sum(counts),width=len(ids),
                         query_rows=int(q[len(ids)])))
    return rows


def _digest22(tensor,torch):
    raw=tensor.view(torch.uint8).numpy().tobytes()
    return dict(dtype=str(tensor.dtype),width=int(tensor.numel()),sha256=sha256(raw).hexdigest())


def _snapshot22(rows,hidden,logits,torch):
    _check22(hidden is not None and hidden.ndim==logits.ndim==2 and
             hidden.shape[0]==logits.shape[0]==rows[0]["score_rows"] and
             hidden.shape[1]==5120 and hidden.dtype==torch.bfloat16 and
             logits.shape[1]>=2 and logits.dtype in (torch.float32,torch.bfloat16),"score ABI")
    for record in rows:
        k=record["flat"]
        h=hidden[k].detach().cpu().contiguous()
        v=logits[k].detach().cpu().contiguous()
        _check22(bool(torch.isfinite(h).all()),"nonfinite hidden row")
        values,indices=torch.topk(v.float(),2,largest=True,sorted=True)
        a,b=values.tolist()
        ids=indices.tolist()
        _check22(_math22.isfinite(a) and _math22.isfinite(b) and a>=b,"unusable logits")
        record.update(hidden=_digest22(h,torch),logits=_digest22(v,torch),
                      top1=digest(ids[:1]),top2=digest(ids[1:]),margin=a-b)


def register():
    _original22()
    if not os.getenv("Q38_OBSERVE"):
        return
    import torch
    from tw_capture import physical,sha
    from vllm_ascend.worker import model_runner_v1 as module
    cls=module.NPUModelRunner
    launch=cls.sample_tokens
    if getattr(launch,"_first22",False):
        return
    observed=cls._sample
    _check22(os.environ["Q38_OBSERVE_LENGTH"]=="65536" and
             sha(module.__file__)==_runner22 and getattr(observed,"_tw_observed",False),
             "unsupported runner or observer")
    cells=dict(zip(observed.__code__.co_freevars,observed.__closure__))
    _check22("serial" in cells and "rank" in cells,"observer binding")
    active=_Context22("first22",default=None)
    fp=None
    seen=set()
    directory=Path(os.environ["Q38_OBSERVE"]).parent/"q38_first22"

    @wraps(launch)
    def enter(self,*args,**kwargs):
        # The runner clears execute_model_state before calling _sample.
        # Retain only the already gathered sample row table for this call.
        if self.execute_model_state is None or torch.distributed.get_rank()!=0:
            return launch(self,*args,**kwargs)
        tag=active.set(self.execute_model_state.sample_hidden_states)
        try:
            return launch(self,*args,**kwargs)
        finally:
            active.reset(tag)

    @wraps(observed)
    def capture(self,logits,spec_decode_metadata):
        nonlocal fp
        hidden=active.get()
        if hidden is None:
            return observed(self,logits,spec_decode_metadata)
        rows=_select22(self,spec_decode_metadata)
        if not rows:
            return observed(self,logits,spec_decode_metadata)
        before=cells["serial"].cell_contents
        _snapshot22(rows,hidden,logits,torch)
        out=observed(self,logits,spec_decode_metadata)
        serial=cells["serial"].cell_contents
        _check22(serial==before+1 and cells["rank"].cell_contents==0,"sampler trace continuity")
        if fp is None:
            logical=torch.npu.current_device()
            _check22(logical==0 and physical(logical)==2,"rank mapping")
            directory.mkdir(mode=0o700)
            fp=(directory/"rank-0.jsonl").open("x",encoding="utf-8",buffering=1)
            print(json.dumps(dict(schema=_schema22,runner=_runner22,rank=0,logical=0,physical=2,
                  pid=os.getpid(),length=_length22,source=sha(__file__))),file=fp)
        # Read back only the selected cells, after the real sampler has run.
        for r in rows:
            pick=int(out.sampled_token_ids[r["slot"],0].detach().cpu().item())
            _check22(0<=pick<logits.shape[-1] and r["prompt"] not in seen,"bad or duplicate pick")
            seen.add(r["prompt"])
            print(json.dumps(dict(r,step=serial,choice=digest([pick])),allow_nan=False,
                             separators=(",",":")),file=fp)
        return out

    enter._first22=True
    cls.sample_tokens=enter
    cls._sample=capture
'''


def render(source):
    check(type(source) is bytes and hashlib.sha256(source).hexdigest()==OBSERVER,"observer drift")
    body=source+b"\n"+EXTRA.replace("@RUNNER@",RUNNER).replace("@SCHEMA@",SCHEMA).encode()
    compile(body,"<tw_observe.first22>","exec")
    return body


def _valid(value):
    return isinstance(value,str) and len(value)==64 and len(bytes.fromhex(value))==32


def _check_domain(r):
    check(all(_valid(r[k]) for k in ("top1","top2","choice","prompt")) and
          r["top1"]!=r["top2"] and type(r["margin"]) in (int,float) and
          math.isfinite(r["margin"]) and r["margin"]>=0,"invalid raw ranking")
    h,v=r["hidden"],r["logits"]
    check(h["dtype"]=="torch.bfloat16" and h["width"]==5120 and
          v["dtype"] in ("torch.bfloat16","torch.float32") and v["width"]>=2 and
          _valid(h["sha256"]) and _valid(v["sha256"]),"invalid tensor metadata")


def _bind(arm,records):
    check(len(records)==len(arm["rows"])==len(arm["events"])==34,"34 first emissions required")
    lookup={(r["step"],r["slot"]):r for r in records}
    check(len(lookup)==len({r["prompt"] for r in records})==34 and
          list(lookup)==sorted(lookup),"duplicate or unordered sample")
    paths={}
    for step,frame in enumerate(arm["layout"],1):
        offset=flat=0
        total=sum(row[2] for row in frame)
        for slot,(key,start,q,count) in enumerate(frame):
            if start<LENGTH:
                check(not count and start+q<=LENGTH,"invalid prefill")
                paths.setdefault(key,[]).append((start,q,slot,offset,total,len(frame)))
                if start+q==LENGTH:
                    r=lookup.get((step,slot))
                    check(r is not None and
                          (r["prompt"],r["start"],r["q"],r["offset"],r["width"],r["query_rows"],
                           r["flat"],r["score_rows"])==
                          (key,start,q,offset,len(frame),total,flat,sum(row[3]+1 for row in frame)),
                          "selected prefill placement")
            flat+=1+count
            offset+=q
    keyed={}
    check(len(paths)==34,"missing prompt history")
    for key,case,events in zip(observed.fc.KEYS,arm["rows"],arm["events"]):
        check(len(events)==len(case["ids"])==512,"output coverage")
        e=events[0]
        r=lookup.pop((e.step,e.slot))
        _check_domain(r)
        history=paths[r["prompt"]]
        check(e.role=="prefill" and e.start+e.length==LENGTH and
              e.offset==r["offset"] and e.start==r["start"] and
              observed.token_hash(case["ids"][:1])==r["choice"] and
              history[0][0]==(case["cached"] or 0) and history[-1][0]+history[-1][1]==LENGTH and
              all(u[0]+u[1]==v[0] for u,v in zip(history,history[1:])),"SSE or chunk history mismatch")
        placed=arm["layout"][e.step-1]
        keyed[key]=dict(r,history=history,request=case["request"],
                        shape=[(q,n) for _,_,q,n in placed])
    check(not lookup,"unassigned observations")
    return keyed


def audit(root,arm):
    """Call after the existing TP4 sampler + SSE audit. root is owner/Aobs or owner/Bobs."""
    root=Path(root)
    summary=arm["summary"]
    plan=read(root/"ENTRY_PLAN.json")
    source=hashlib.sha256(render((HERE/"tw_observe.py").read_bytes())).hexdigest()
    check(root.name in ("Aobs","Bobs") and root.parent.name==summary["owner"] and
          digest(root/"ENTRY_PLAN.json")==summary["plan_sha256"] and
          plan["plugin_hashes"]["tw_observe.py"]==source==digest(root/"site/tw_observe.py"),
          "observer or owner drift")
    directory=root/"q38_first22"
    trace=directory/"rank-0.jsonl"
    check(not directory.is_symlink() and list(directory.iterdir())==[trace] and not trace.is_symlink(),
          "probe file inventory")
    baseline=root/"q38_observe/sample-0.jsonl"
    data=baseline.read_bytes()
    check(hashlib.sha256(data).hexdigest()==summary["trace_sha256"][baseline.name],
          "legacy observation changed")
    old=json.loads(data.splitlines()[0])
    data=trace.read_bytes()
    header,*items=[json.loads(line) for line in data.splitlines()]
    check(header==dict(old,schema=SCHEMA,runner=RUNNER) and
          old["rank"]==old["logical"]==0 and old["physical"]==2 and
          old["source"]==source and old["length"]==LENGTH,"first probe vs worker")
    records=_bind(arm,items)
    return dict(owner=summary["owner"],role=root.name,trace_sha256=hashlib.sha256(data).hexdigest(),
                sse_set_sha256=summary["sse_set_sha256"],records=records)


def _picked(r):
    if r["choice"]==r["top1"]:
        return "top1"
    if r["choice"]==r["top2"]:
        return "tied_second" if r["margin"]==0 else "second"
    return "outside_top2"


def compare(left,right):
    """Export equality counts and first-token evidence, never individual identifiers."""
    check((left["role"],right["role"])==("Aobs","Bobs") and
          all(left[k]!=right[k] for k in ("owner","trace_sha256","sse_set_sha256")) and
          all(set(arm["records"])==set(observed.fc.KEYS) for arm in (left,right)),"pair identity")
    counts=Counter()
    warm=0
    details={}
    diffs=[]
    by_first={"same":Counter(),"different":Counter()}
    for key in observed.fc.KEYS:
        x,y=left["records"][key],right["records"][key]
        check((x["request"],x["prompt"])==(y["request"],y["prompt"]) and
              all((x[k]["width"],x[k]["dtype"])==(y[k]["width"],y[k]["dtype"])
                  for k in ("hidden","logits")),"request or ABI mismatch")
        same=x["choice"]==y["choice"]
        if key.startswith("warmup"):
            warm+=int(same)
            continue
        def equal(*fields):
            return all(x[k]==y[k] for k in fields)
        flags=dict(same_hidden=equal("hidden"),same_logits=equal("logits"),
                   same_top1=equal("top1"),same_top2_set={x["top1"],x["top2"]}=={y["top1"],y["top2"]},
                   same_margin=equal("margin"),same_first_token=same,
                   same_chunks=[p[:2] for p in x["history"]]==[p[:2] for p in y["history"]],
                   same_prefill_placement=equal("history"),same_last_slot=equal("slot"),
                   same_last_chunk=equal("start","q"),same_last_offset=equal("offset"),
                   same_last_shape=equal("query_rows","width","shape"),
                   same_last_placement=equal("slot","start","q","offset","query_rows","width","flat","shape"))
        counts.update(flags)
        group=by_first["same" if same else "different"]
        group["requests"]+=1
        group.update(flags)
        if not same:
            diffs.append(key)
        if not same or key in ("request-01","request-04"):
            details[key]=dict(flags,margin=[x["margin"],y["margin"]],choice_rank=[_picked(x),_picked(y)],
                              unique_top1=[r["margin"]>0 for r in (x,y)],
                              chunk_sizes=[[p[1] for p in r["history"]] for r in (x,y)],
                              last_placement=[{k:r[k] for k in ("slot","offset","q","flat","width",
                                              "query_rows","score_rows")} for r in (x,y)])
    return dict(measured=32,warmup_first_exact=warm,first_mismatch_keys=diffs,counts=counts,
                by_first_token=by_first,details=details,trace_sha256=[left["trace_sha256"],right["trace_sha256"]],
                slot_base=0,offset_base=0,formal_performance=False,causal_attribution=False,
                numerical_gate_passed=False)

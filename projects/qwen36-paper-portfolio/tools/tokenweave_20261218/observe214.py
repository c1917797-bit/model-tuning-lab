"""Supplement S211 with raw whole-service equality. No score or historical alignment changes."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from q64_audit import check, digest, read
from read170 import manifest
from matrix211 import FINAL
from wave183 import PAT
from detail197 import AUDIT
from loss208 import first_diff
from cross213 import rows, diff, TRIAL
from review200 import OLD


def separate(trace,packets,barrier,minimum):
    # On a serial HTTP stream every scored packet needs at least one decode
    # after its last prefill if all answers contain >=2 tokens. The final,
    # unscored request has a single token and can itself be chunked.
    check(minimum>=2 and len(packets)>0 and barrier==packets[0][0],"not serial multi-token")
    starts=[]
    for j,(step,n,c,d,g) in enumerate(trace):
        check(j==step and 1<=n+d<=32 and bool(n)==bool(c) and d<=g<=2*d,"step")
        if n and not d and (j==0 or trace[j-1][3]):
            starts.append(j)
    check(len(starts)==len(packets)+1 and starts[0]==0,"ambiguous boundary")
    tail=trace[starts[-1]:]
    check(all((n,d,g)==(1,0,0) for _,n,c,d,g in tail) and
          sum(t[2] for t in tail)==len(barrier),"barrier volume")
    gaps=[]
    seen=set()
    for ps,left,right in zip(packets,starts[:-1],starts[1:],strict=True):
        check(trace[right-1][3]>0 and sum(x[1] for x in trace[left:right])>=len(ps),"partial packet")
        reuse=0
        for p in ps:
            for n in range(896,len(p),896):
                key=tuple(p[:n])
                reuse+=int(key in seen)
                seen.add(key)
        gap=sum(map(len,ps))-sum(x[2] for x in trace[left:right])
        check(0<=gap<=reuse*896 and gap%896==0,"prefix budget")
        gaps.append(gap)
    return dict(boundaries=starts,barrier=[x[2] for x in tail],gaps=gaps)


def stream(root,score):
    paths=sorted(root.glob("batch-*"))
    check(len(paths)==12,"packet count")
    ids=[]
    inputs=[]
    prompts=[]
    ends=0
    for p in paths:
        h=read(p/"HTTP.json")
        check(ends<=h["begin"]<h["end"] and h["request"]==digest(p/"REQUEST.json") and
              h["response"]==digest(p/"RESPONSE.json"),"concurrent or changed")
        ends=h["end"]
        inputs.append(h["request"])
        ps=read(p/"REQUEST.json")["prompt"]
        choices=read(p/"RESPONSE.json")["choices"]
        check(len(choices)==len(ps)==32,"coverage")
        prompts.append(ps)
        for pos,c in enumerate(choices):
            j=int(p.name.split("-")[-1])+pos
            row=score[len(ids)]
            seq=c["token_ids"]
            check(c["index"]==pos and j==row["ordinal"] and c["finish_reason"]==row["finish"]
                  and sha256(json.dumps(seq,separators=(",",":")).encode()).hexdigest()==row["ids"],"binding")
            ids.append((j,seq,c["finish_reason"]))
    check(len(score)==len(ids)==384,"count")
    body=read(root/"retirement-barrier/REQUEST.json")
    check(body["max_tokens"]==1 and body["ignore_eos"] is True and len(body["prompt"])==1,"barrier")
    text=(root/"server.stdout").read_text(errors="replace")
    trace=[tuple(map(int,x)) for x in PAT.findall(text)]
    check(len(trace)==text.count("Iteration("),"iteration coverage")
    part=separate(trace,prompts,body["prompt"][0],min(len(x[1]) for x in ids))
    return inputs,ids,trace,part


def unmatched(l):
    part=l/"tw195-resume.4gXHL2fW"
    receipt=l/TRIAL/"audit32-122.json"
    check(digest(receipt)=="8987a683e62be8bea729aa1eb4d80ed081fb6105c8da1116161e65fd6e9db4c0","122 audit")
    f,d=rows(l/read(receipt)["owner"]/"candidate")
    arms=[]
    for k in (32,64):
        p=part/str(k)/"part-122/A.score.json"
        a,t=rows(l/read(p)["owner"]/"native")
        check([i["request"] for i in f]==[i["request"] for i in a],"122 inputs")
        arms.append(t)
    a,b=arms
    current=diff(d,a)
    check(sorted(current)==read(receipt)["versus_AB"][0]["different"],"122 comparison")
    return dict(matches64A=sorted(current-diff(d,b)),
                unmatched=[dict(ordinal=j,first32=first_diff(a[j][0],d[j][0]),first64=first_diff(b[j][0],d[j][0]))
                           for j in sorted(current&diff(d,b))])


def inspect(l,v):
    ref=v/"review-mmlu.json"
    check(digest(ref)==FINAL,"frozen source")
    old=l.parent/OLD
    source=old/"tw180-release.PXYluumt"
    streams=[]
    for k in (32,64):
        part=source/str(k)/"part-038"
        saved=read(ref)["profiles"][str(k)]
        pin=saved["receipts"][saved["indices"].index(38)]
        cards=[read(part/f"{a}.score.json") for a in "AB"]
        check(manifest(part,[x["owner"] for x in cards])==pin,"receipt")
        for card,role in zip(cards,("native","candidate"),strict=True):
            streams.append(stream(old/card["owner"]/role,card["scored"]))
    check(all(x==streams[0] for x in streams),"unequal whole service")
    inputs,ids,trace,part=streams[0]
    prior=old/"tw197-aa.Nn6JtvST/audit197.json"
    d=old/"tw196-burst.ZHouOUAY/audit196.json"
    now=l/TRIAL/"audit32-71.json"
    check(digest(prior)==AUDIT and digest(d)==read(prior)["trial"] and
          digest(now)=="878bf2eff7068eda54eef35e9eb3b065718bdeed0821c71a5460a703ea5db441","compare receipts")
    frames,r=rows(l/read(now)["owner"]/"candidate")
    prev,earlier=rows(old/read(d)["owner"]/"candidate")
    rep,repeated=rows(old/read(prior)["owner"]/"native")
    check([f["request"] for f in frames]==[f["request"] for f in prev]==[f["request"] for f in rep],"071 inputs")
    check(not diff(earlier,r) and sorted(diff(repeated,r))==read(prior)["repeat_vs_D"],"071 outputs")
    return dict(whole038=dict(steps=len(trace),rows=len(ids),tokens=sum(len(s) for _,s,_ in ids),
                              identical_services=len(streams),**part),
                repeat071=dict(count=len(r),same_steps=prev==frames,prior_trial_exact=len(r)-len(diff(earlier,r)),
                               native_repeat_exact=len(r)-len(diff(repeated,r))),
                free122=unmatched(l),formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]),Path(sys.argv[2])),sort_keys=True))

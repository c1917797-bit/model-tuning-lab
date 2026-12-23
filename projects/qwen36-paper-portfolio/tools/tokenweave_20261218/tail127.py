"""Read the S127 Q32 tail against two fixed native row sources on yyp.

Usage: python3 -B tail127.py ABS_STAGE AUDIT_SHA
This is a post-write diagnostic, not permission to time or replace A60.
Rows of the next post-write are not snapshots of the previous kernel input.
No prompts, tokens, digests, cache addresses or private paths are returned.
"""
from collections import Counter, namedtuple
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys

import compare64 as row
import read125 as base


Point = namedtuple("Point","depths states")
INPUTS = "6e26721302b63399efe441e7495bda82a514fc5df57b65fa87f529e4e0b7a7ef"
Q = 32768
NATIVE = "47368c54d09751019c5d0403e67aefa00c29a81932640ad521369c44cda3708e"
FOCUS = ((805,46,"ssm"),(807,5,"ssm"),(812,48,"ssm"),
         (822,15,"k"),(822,15,"v"),(822,16,"ssm"),(822,16,"conv"))


def need(ok,msg):
    if not ok:
        raise ValueError("S127 "+msg)


def sha(data):
    return sha256(data).hexdigest()


def tokens(xs):
    return sha(struct.pack(f"<{len(xs)}I",*xs))


def client(fetch):
    """Use sealed HTTP payloads for identity, never arrival order."""
    names,outputs,pins={},{},[]
    for key in ["warmup-%02d"%i for i in range(2)]+["request-%02d"%i for i in range(32)]:
        path="client/"+key+"/"
        payload=fetch(path+"request.json")
        pins.append(sha(payload))
        ids=json.loads(payload)["prompt"]
        need(len(ids)==Q,"prompt length")
        identity=tokens(ids)
        receipt=json.loads(fetch(path+"receipt.json"))
        wire=fetch(path+"response.sse")
        need(receipt["key"]==key and not receipt["error"] and receipt["http_status"]==200
             and receipt["request_sha256"]==pins[-1] and sha(wire)==receipt["sse_sha256"],
             "HTTP binding")
        lines=[l[5:].strip() for l in wire.splitlines() if l.startswith(b"data:")]
        need(lines and lines.pop()==b"[DONE]","incomplete stream")
        choices=[c for line in lines for c in json.loads(line).get("choices",[])]
        chunks=[c["token_ids"] for c in choices if c.get("token_ids")]
        need([c["finish_reason"] for c in choices if c.get("finish_reason")]==["length"]
             and chunks==[c["token_ids"] for c in receipt["events"] if c["token_ids"]]
             and [v for chunk in chunks for v in chunk]==receipt["output_token_ids"]
             and len(receipt["output_token_ids"])==512,"output binding")
        names[identity]=key
        outputs[identity]=chunks
    need(len(names)==34 and sha("".join(pins).encode())==INPUTS,"frozen request set")
    return names,outputs


def sampler(frames,names,outputs):
    layout,decisions,emitted,drafts=[],[],[],[]
    seen,counts=Counter(),Counter()
    for i,frame in enumerate(frames):
        rows,results=frame["rows"],frame["results"]
        need(frame["rank"]==0 and frame["step"]==i+1 and
             0<len(rows)==len(results)==len({r[0] for r in rows})<=32,"sample frame")
        layout.append(rows)
        decisions.append({})
        emitted.append([])
        drafts.append([])
        for j,((key,start,q,num),result) in enumerate(zip(rows,results)):
            n,accepted,one,all_ids,draft=result
            need(key in names and 0<=start and q>0 and num in (0,1)
                 and ((start<Q and start+q<=Q and num==0 and counts[key]==0)
                      or (start>=Q and start==Q+counts[key]-1 and q==num+1))
                 and type(n) is int and n==1+int(accepted is True)
                 and ((num==0 and accepted is None and draft is None) or
                      (num==1 and type(accepted) is bool and base.pin(draft)
                       and accepted==(one==draft))),"sampler geometry or MTP1")
            if start+q<Q:
                continue
            part=outputs[key][seen[key]]
            need(len(part)==min(n,512-counts[key])>0 and tokens(part[:1])==one
                 and (len(part)<n or tokens(part)==all_ids),"HTTP vs actual emissions")
            decisions[i][j]=(counts[key]+1,accepted)
            emitted[i].append(result)
            drafts[i].append(draft)
            seen[key]+=1
            counts[key]+=len(part)
    need(all(counts[k]==512 and len(outputs[k])==seen[k] for k in names),"sample coverage")
    later={}
    following=[{} for _ in frames]
    for i in reversed(range(len(frames))):
        for j,(key,*_) in enumerate(layout[i]):
            following[i][j]=later.get(key)
            later[key]=(i,j)
    return dict(names=names,layout=layout,decisions=decisions,following=following,
                outputs=emitted,drafts=drafts,selected=row._select(layout),
                ranks=[],geometry=[],records=[])


def rank_data(run,rank,head,lines,sub):
    pick=run["selected"]
    need(len(lines)==len(run["layout"]) and len(pick)==len(sub),"coverage")
    records,geometry,points={},{},[]
    by_step=dict(zip(pick,sub))
    for i,(line,frame) in enumerate(zip(lines,run["layout"])):
        raw=json.loads(line)
        digest=sha(json.dumps([r[:3] for r in frame],separators=(",",":")).encode())
        need(raw["step"]==i+1 and raw["layout"]==digest and
             (raw["mode"],raw["replay"]) in (("FULL",1),("NONE",0)),"frame layout")
        widths=tuple(q if p>=Q else 1 for _,p,q,_ in frame)
        need(tuple(len(v) for v,_ in raw["sequence"])==widths,"slot coverage")
        depths=tuple(d for _,d in raw["sequence"])
        need(all(type(d) is int and d in (0,1,2) for d in depths),"depth")
        states=raw["states"]
        need(len(states)==128 and all((l,k)==key and base.pin(h) for (l,k,_,h),key
                                     in zip(states,row.LAYERS)),"state inventory")
        point=Point(depths,bytes.fromhex("".join(h for _,_,_,h in states)))
        points.append(point)
        geometry[i]=(raw["mode"],depths,raw["page"],widths)
        if i in by_step:
            records[i]=row._record(json.loads(by_step[i]),head,raw,frame,point)
    need(not rank or geometry==run["geometry"][0],"rank geometry")
    run["records"].append(records)
    run["ranks"].append(points)
    run["geometry"].append(geometry)


def source(stage,doc,name):
    candidate=name=="B127"
    if candidate:
        root=stage.parent.parent/doc["owner"]/"Bobs"
        manifest,seal=stage/"evidence",doc["inventory"]
    else:
        owner,path,seal,cache0,rows0=base.ARMS[name]
        root=stage.parent.parent/owner
        manifest=stage.parent/path
    files=base.inventory(base.read(manifest,seal))
    def fetch(relative,pin=None):
        k=root.name+"/"+relative
        need(k in files and (pin is None or files[k]==pin),"inventory "+name)
        return base.read(root/relative,files[k])
    need(base.read(root.parent/"exit_code",files["exit_code"]).strip()==b"0","owner exit")
    src=sha(fetch("site/tw_observe.py"))
    need(not candidate or src==doc["source_pair"][1]==doc["cache"]["source"],"B observer")
    names,out=client(fetch)
    pids=set()
    for rank in range(4):
        key="rank-%d.jsonl"%rank
        cpin=doc["cache"]["trace_sha256"][key] if candidate else (cache0 if not rank else None)
        rpin=doc["row127"][rank] if candidate else (rows0 if not rank else None)
        header,*cache=fetch("q38_cache41/"+key,cpin).splitlines()
        head=json.loads(header)
        sampler_head,*samples=fetch("q38_observe/sample-%d.jsonl"%rank).splitlines()
        pid=head["pid"]
        expected=dict(rank=rank,logical=rank,physical=rank+2,length=Q,pid=pid,source=src)
        need(type(pid) is int and pid>0 and json.loads(sampler_head)==expected and
             head==dict(expected,candidate=candidate,schema=41),"worker identity")
        pids.add(pid)
        if rank==0:
            run=sampler([json.loads(s) for s in samples],names,out)
            if not candidate:
                need(len(samples)==849 and run["selected"]==list(range(781,847)),
                     "native tail coverage")
            else:
                need(len(samples)==doc["cache"]["steps"],"B frame count")
        else:
            need(len(samples)==len(run["layout"]),"rank length")
            for i,s in enumerate(samples):
                record=json.loads(s)
                need(record["step"]==i+1 and record["rank"]==rank and record["results"] is None
                     and record["rows"]==run["layout"][i],"rank sample")
        rank_data(run,rank,head,cache,fetch("q38_row64/"+key,rpin).splitlines())
    need(len(pids)==4,"overlapping worker identities")
    run.update(candidate=candidate,source=src)
    return run


def post(a,b,t,r,c,u):
    """Equality of the later write, not of its input, over one request."""
    kind=row.LAYERS[c][1]
    frame=a["layout"][t]
    n=2 if kind=="conv" else 0
    start=sum(q+n for _,_,q,_ in frame[:u])
    width=frame[u][2]
    x,y=[z["records"][r][t].parts[c] for z in (a,b)]
    equal=[x[32*j:32*(j+1)]==y[32*j:32*(j+1)] for j in range(start,start+n+width)]
    return dict(all_active=all(equal),new_rows=all(equal[n:]),current=equal[n],
                draft=equal[n+1] if width==2 else None)


def observation(a,b,i,r,c,j,k,at,end):
    hit=row._hit(a,b,i,r,c,j,k,at,end)
    keep=("step","rank","layer","field","request","role","first_output_position")
    result={x:hit[x] for x in keep}
    result["request_offset"]=k
    result["mode"]=a["geometry"][r][i][0]
    for label,side in (("native","A"),("B127","B")):
        d=hit[side]
        result[label]={name:d[name] for name in (
            "accepted","next_step","next_paired","next_depth","state_expected","status",
            "matches_next_depth_slot","next_history_equal","same_base") if name in d}
        result[label]["emitted"]=1+int(d["accepted"] is True)
    nxt=a["following"][i][j]
    result.update(next_post=None,followed=0,first_later_equal_step=None,all_later_equal=None)
    same=True
    while nxt is not None and nxt==b["following"][i][j]:
        t,u=nxt
        if t>=end or t not in a["records"][r] or t not in b["records"][r]:
            break
        check=post(a,b,t,r,c,u)
        if not result["followed"]:
            result["next_post"]=check
        result["followed"]+=1
        if check["all_active"] and result["first_later_equal_step"] is None:
            result["first_later_equal_step"]=t+1
        same=same and check["all_active"]
        result["all_later_equal"]=same
        i,j=t,u
        nxt=a["following"][i][j]
    return result


def compare(a,b):
    need(a["names"]==b["names"],"request set")
    end,stop=row._common(a,b)
    selected=[i for i in a["selected"] if i<end]
    need(selected==[i for i in b["selected"] if i<end],"paired tail coverage")
    outside=set(range(end)).difference(selected)
    outside_diff=sum(any(x[i].states!=y[i].states for x,y in zip(a["ranks"],b["ranks"]))
                     for i in outside)
    counts,roles,next_write=Counter(),Counter(),Counter()
    first=first_selected=None
    windows={(s,l,k):dict(step=s,layer=l,field=k,paired=s-1 in selected,
                          checked=0,different=0,ranks=[],first=None) for s,l,k in FOCUS}
    total=changes=channels=0
    steps={}
    for i in selected:
        frame=a["layout"][i]
        for c,(layer,kind) in enumerate(row.LAYERS):
            span=list(row._span(frame,kind))
            window=windows.get((i+1,layer,kind))
            for r in range(4):
                x,y=[side["records"][r][i].parts[c] for side in (a,b)]
                h,g=[side["ranks"][r][i].states[c*32:(c+1)*32] for side in (a,b)]
                need(len(x)==len(y)==32*len(span) and (x==y)==(h==g),"whole vs row disagreement")
                total+=len(span)
                if window is not None:
                    window["checked"]+=len(span)
                if x==y:
                    continue
                channels+=1
                mismatches=[]
                for at,(j,k) in enumerate(span):
                    if x[32*at:32*(at+1)]==y[32*at:32*(at+1)]:
                        continue
                    changes+=1
                    counts[kind]+=1
                    key=frame[j][0]
                    role="history" if k<0 else ("current" if k==0 else "draft")
                    roles[kind+"_"+role]+=1
                    event=steps.setdefault(i+1,dict(layer=layer,fields=[],changed=0,requests=[]))
                    if layer==event["layer"] and kind not in event["fields"]:
                        event["fields"].append(kind)
                    event["changed"]+=1
                    if a["names"][key] not in event["requests"]:
                        event["requests"].append(a["names"][key])
                    hit=observation(a,b,i,r,c,j,k,at,end)
                    first=first or hit
                    if kind=="ssm":
                        predicted=[hit[z]["state_expected"] for z in ("native","B127")]
                        label=("selected" if predicted==[True,True] else
                               "unselected" if predicted==[False,False] else "unknown")
                        status=("unobserved" if hit["next_post"] is None else
                                "equal" if hit["next_post"]["all_active"] else "different")
                        next_write[label+"_next_"+status]+=1
                        if label=="selected" and first_selected is None:
                            first_selected=hit
                    if window is not None:
                        window["different"]+=1
                        window["first"]=window["first"] or hit
                        mismatches.append([a["names"][key],k])
                if window is not None:
                    window["ranks"].append(dict(rank=r,changed=mismatches))
    return dict(prefix_steps=end,stop=stop,paired_steps=len(selected),
                unpaired_steps=[len(side["selected"])-len(selected) for side in (a,b)],
                paired_rows=total,changed_rows=changes,changed_channels=channels,
                changed_steps=steps,changed_unselected_steps=outside_diff,
                by_field=counts,by_role=roles,ssm_expected_and_next_post=next_write,
                first=first,first_expected_ssm=first_selected,targets=list(windows.values()))


def review(stage,pin):
    need(stage.is_absolute() and stage.resolve(strict=True)==stage,"absolute stage")
    doc=json.loads(base.read(stage/"audit.json",pin))
    cache=doc["cache"]
    need(re.fullmatch(r"tw127-ragged\.[a-zA-Z0-9]{8}",doc["owner"])
         and cache["owner"]==doc["owner"] and cache["candidate"] is True
         and doc["source_pair"]==[NATIVE,cache["source"]] and cache["ranks"]==4
         and len(doc["row127"])==4 and all(base.pin(q) for q in doc["row127"])
         and doc["formal"] is False and doc["numerical_gate_passed"] is False,
         "S127 identity")
    b=source(stage,doc,"B127")
    a=source(stage,doc,"A69")
    control=source(stage,doc,"R72")
    need(a["source"]==control["source"]!=b["source"],"observer scope")
    native=compare(a,control)
    need(native["paired_steps"]==66 and native["paired_rows"]==1522176
         and native["changed_rows"]==native["changed_unselected_steps"]==0
         and native["prefix_steps"]==849 and native["stop"] is None,"S72 native replay")
    result=dict(A69=compare(a,b),R72=compare(control,b),native_check=dict(steps=66,
                ranks=4,rows=native["paired_rows"],different=0),B_steps=len(b["layout"]),
                B_selected=len(b["selected"]),original_exit=doc["diagnostic_exit"],
                formal=False,numerical_gate_passed=False,timing_authorized=False,
                pre_state_observed=False,kernel_reads_observed=False,causal_attribution=False,
                scope="Target post-writes only. A69 native, R72 capacity control. A60 retained. "
                "Expected selection uses emitted count and next metadata. Later equality means "
                "same request, field, layer and rank among paired observed writes only. "
                "Steps one-based. Offsets -2/-1 history, 0 current, 1 draft. Null means unknown.")
    need(not re.search(r"[0-9a-f]{64}",json.dumps(result)),"private digest")
    return result


if __name__=="__main__":
    path,digest=sys.argv[1:]
    print(json.dumps(review(Path(path),digest),sort_keys=True,allow_nan=False))

"""Step 823 native FIA repeatability. Each shadow score is discarded, never timed."""
import json
import dispatch26 as d
from dispatch26 import HERE,t,w,digest,private,check,review

ATTENTION="bea4e410f797557e29cedbb495024147606e74b0e056d725194760ca69296eba"
PINS={"dispatch26.py":"e90b824f6edda31cb2b4d2d4ebe929746c9a3bfc981f11330393f3c37a96cf9d",
      "repeat26_probe.py":"6d9ec610c4e6b83b9663e9844d0f618200510aa605679298ed563340d324786b"}
DEVICE="f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9"


def render(prompt):
    for k,h in PINS.items():
        check(digest(HERE/k)==h,"probe source drift "+k)
    body=d.render(prompt)+f"\n_ATTENTION26={ATTENTION!r}\n_DEVICE26={DEVICE!r}\n".encode()+w.blob(HERE/"repeat26_probe.py")
    compile(body,"<tw_observe.repeat26>","exec")
    return body


def setup(helpers,workspace):
    a,control,p=private(d.setup,render=render)(helpers,workspace)
    for ctx in (a,p):
        ctx.binding.update(device_impl=DEVICE,repeat_sources=PINS,attention_impl=ATTENTION)
    return a,control,p


expected=private(t.expected,__file__=__file__)


def valid_delta(z,height,same):
    check(set(z)=={"total","target","draft"} and type(z["total"]) is int,"count")
    vals=z["target"]+z["draft"]
    check(len(z["target"])==len(z["draft"])==6 and
          all(type(v) is int and 0<=v<=256 for v in vals) and
          sum(vals)<=z["total"]<=sum(vals)+(height-2)*1536 and (z["total"]==0)==same,"delta")


def summarize(items):
    check([x["layer"] for x in items]==list(range(3,64,4)),"layers")
    changes=[]
    for item in items:
        full,single=item["full"],item["single"]
        check(len(full)==6 and len(single)==2 and len(item["repeats"])==5 and
              all(map(review.valid,[item["query"]]+full+single)),"score digests")
        for z,h in zip(item["repeats"],full[1:]):
            valid_delta(z,25,full[0]==h)
        valid_delta(item["single_repeat"],2,single[0]==single[1])
        valid_delta(item["geometry"],2,item["target_pair"]==single[0])
        check(review.valid(item["target_pair"]),"target digest")
        different=[z for z in item["repeats"] if z["total"]]
        if different or item["single_repeat"]["total"] or item["geometry"]["total"]:
            changes.append(dict(layer=item["layer"],repeat=different,
                                solo=item["single_repeat"],geometry=item["geometry"]))
    return dict(calls=len(items),full_repeats=5*len(items),solo_repeats=len(items),changes=changes)


def fetch(ctx,owner,arm,rows):
    result,projections=d.extract(ctx,owner,arm,rows)
    result["repeat_complete"]=False
    if not result["geometry_match"] or not result["device_bound"]:
        return result,projections
    bound=result["projection_complete"] and result["reductions_agree_across_ranks"]
    for rank in range(4):
        path=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"/f"sample-{rank}.jsonl"
        raw=w.blob(path)
        check(w.sha(raw)==arm["summary"]["trace_sha256"][path.name],"repeat receipt")
        report=json.loads(raw.splitlines()[d.STEP])["dispatch26"]
        record=result["ranks"][rank]
        items=report.get("score_calls",[]) if report else []
        record["observed_score_calls"]=len(items)
        if len(items)!=16 or record["errors"] or record["stream_capture"] is not False:
            bound=False
            continue
        record["repeat"]=summarize(items)
    result["repeat_complete"]=bool(bound)
    return result,projections


def audit(opt,a,control,p):
    doc=private(d.audit,expected=expected,extract=fetch)(opt,a,control,p)
    doc["repeat_complete"]=all(item["repeat_complete"] for item in doc["dispatch"].values())
    doc["repeat_diagnostic_only"]=True
    doc["replay_exact"]=doc["replay_exact"] and doc["repeat_complete"]
    return doc


if __name__=="__main__":
    private(t.main,__file__=__file__,setup=setup,expected=expected,audit=audit)()

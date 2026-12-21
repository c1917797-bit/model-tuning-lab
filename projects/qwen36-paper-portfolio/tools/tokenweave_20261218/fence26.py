"""Readiness control for the native repeat26 observer. No performance claim."""
import json
import repeat26 as r
from repeat26 import HERE,t,w,digest,private,check
import dispatch26 as d

SOURCE="a7f9730dee3c81b3f0d17c277c3971927799194c18b6d0be3c22f4f1f6b1d335"
LAYERS=list(range(3,64,4))


def render(prompt):
    check(digest(HERE/"repeat26.py")==SOURCE,"repeat source")
    original=r.render(prompt)
    body=w.free21.patch(original,w.sha(original),[
        ('    report["score_calls"]=[]','    report["score_calls"]=[]\n    report["fences26"]=[]'),
        ('        def fia(*args,**kwargs):\n            result=op(*args,**kwargs)',
         '        def fia(*args,**kwargs):\n'
         '            if _thread26()==thread and not t.npu.is_current_stream_capturing():\n'
         '                t.npu.synchronize()\n'
         '                report["fences26"].append(layer)\n'
         '            result=op(*args,**kwargs)')])
    compile(body,"<tw_observe.fence26>","exec")
    return body


def setup(helpers,workspace):
    a,control,p=private(r.setup,render=render)(helpers,workspace)
    for ctx in (a,p):
        ctx.binding.update(repeat_launcher=SOURCE,pre_fia_fence=LAYERS)
    return a,control,p


expected=private(t.expected,__file__=__file__)


def fetch(ctx,owner,arm,rows):
    point,projections=r.fetch(ctx,owner,arm,rows)
    if point["geometry_match"] and point["device_bound"]:
        for rank,record in enumerate(point["ranks"]):
            path=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"/f"sample-{rank}.jsonl"
            raw=w.blob(path)
            check(w.sha(raw)==arm["summary"]["trace_sha256"][path.name],"repeat receipt")
            frame=json.loads(raw.splitlines()[d.STEP])["dispatch26"]
            actual=frame.get("fences26",[]) if frame else []
            record["fences26"]=actual
            if actual!=LAYERS:
                point["repeat_complete"]=False
    return point,projections


audit=private(r.audit,expected=expected,fetch=fetch)


if __name__=="__main__":
    private(t.main,__file__=__file__,setup=setup,expected=expected,audit=audit)()

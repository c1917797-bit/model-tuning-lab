"""One difference from workspace29: initialize private workspace bytes.
No changes to attention operands, lengths, logical output or K/V.
"""
import json
import sys
from pathlib import Path
import workspace29 as parent
from split29 import check, digest, main

PIN="17bc20aaccd3d99abcd550830008b43e10aee389e8525c943a2e9b673074eee6"


def render(obs):
    check(digest(Path(parent.__file__))==PIN,"unbound v1 adapter")
    body=parent.render(obs)
    marker=b"    addr=dest.data_ptr()\n    result=tn.npu_fused_infer_attention_score.out"
    record=b"same_stream=True,score_calls=1,private=True"
    check(body.count(marker)==body.count(record)==1,"one workspace and one score")
    body=body.replace(marker,b"    ws.zero_()\n"+marker).replace(record,record+b",cleared=True")
    compile(body,"<tw_observe.clear29>","exec")
    return body


def extract(ctx,owner,arm,rows):
    result=parent.extract(ctx,owner,arm,rows)
    root=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"
    cleared=total=0
    for rank in range(4):
        path=root/f"sample-{rank}.jsonl"
        check(digest(path)==arm["summary"]["trace_sha256"][path.name],"sampler changed")
        for line in path.read_bytes().splitlines()[1:]:
            rec=json.loads(line)["workspace29"]
            if rec is not None:
                for call in rec["calls"]:
                    check(call.get("cleared") is True,"missing initialization")
                    cleared+=1
                    total+=call["workspace_bytes"]
    check(cleared==result["score_calls"]>0,"initialization coverage")
    return dict(result,cleared=cleared,total_bytes=total)


if __name__=="__main__":
    main(sys.modules[__name__])

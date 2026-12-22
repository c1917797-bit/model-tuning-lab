"""Read the actual logical paged view, without requiring dense physical pages."""
import sys
from pathlib import Path
import kv29 as kv
import split29 as split
from kv29 import check, digest, w

PIN="a52399ea775453187373e526cedac65ffd4fd09c62d57642df913bd9a3c89389"


def render(obs):
    check(digest(Path(kv.__file__))==PIN,"unbound logical reader")
    body=kv.render(obs)
    # A page may be a slice of a larger allocation. Read the original
    # shape and strides, never flatten capacity or assume adjacent pages.
    src=w.free21.patch(body,w.sha(body),[
        ("and k.is_contiguous() and v.is_contiguous()",
         "and all(x.view(len(x),p,256).stride(-1)==1 and x.view(len(x),p,256).stride(1)==256 "
         "and x.view(len(x),p,256).stride(0)>=p*256 for x in (k,v))"),
        ("return dict(slot=11,rows=[22,23],tokens=n,history_tokens=n-2,block_size=p,",
         "return dict(slot=11,rows=[22,23],tokens=n,history_tokens=n-2,block_size=p,\n"
         "                strides=[list(x.view(len(x),p,256).stride()) for x in (k,v)],"),
        ("_error26(report,\"score\",exc)",
         "_error26(report,\"score\",exc)\n"
         "                    if layer in (3,7):\n"
         "                        report.setdefault('kv_probe_failure',[]).append(dict(layer=layer,"
         "key_stride=list(kwargs['key'].stride()),val_stride=list(kwargs['value'].stride()),"
         "mask_shape=list(kwargs['atten_mask'].shape),mask_dtype=str(kwargs['atten_mask'].dtype),"
         "reason=str(exc)[:96] if str(exc).startswith('KV29') else type(exc).__name__))")])
    compile(src,"<tw_observe.stride29>","exec")
    return src


def extract(ctx,owner,arm,rows):
    result=kv.extract(ctx,owner,arm,rows)
    if result["complete"]:
        for r in result["ranks"]:
            for layer in r["layers"][:2]:
                d=layer["logical_kv"]
                check(len(d["strides"])==2 and all(len(x)==3 and x[1:]==[256,1] and
                      x[0]>=256*d["block_size"] for x in d["strides"]),"KV29 invalid layout")
    return result


def checked(job,owner):
    result=split.audit(job,owner)
    result["reference_exact"]=result["ordered_exact"]
    result["ordered_exact"]=bool(result["reference_exact"] and result["extra"]["probe"]["complete"])
    return result


compare=kv.compare
if __name__=="__main__":
    split.private(split.main,audit=checked)(sys.modules[__name__])

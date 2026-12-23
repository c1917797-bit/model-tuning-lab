"""Reproducible, node-local plugin-only wheels for the two timed deployments."""
import base64
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import zipfile

SITES={
    32:("tw26-cm.0sA8Nq8d","9c3b56fb04bf2454b38f3fc536b813a6be0d762fb568984eb8081b832982dffe"),
    64:("tw53-m1.wDAnx3gO","00ae6421e5268e0a35dad572fb94927eef29afb7f9ac9ea65b49deff7effb09b"),
}
INFO="q38_weave-0.1.dist-info/"
META=b"Metadata-Version: 2.1\nName: q38_weave\nVersion: 0.1\n"
HOOK=b"[vllm.general_plugins]\nq38_weave = tw_live:register\n"
MODULES={"tw_live.py","tw_lean.py","tw_stream.py","tw_capture.py","vtc22.py"}


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def checked(p,pin):
    need(p.is_file() and p.resolve()==p,"source path")
    data=p.read_bytes()
    need(sha256(data).hexdigest()==pin,"bad "+p.name)
    return data


def payload(d,k):
    name,pin=SITES[k]
    root=d.parent/name/"candidate"
    plan=json.loads(checked(root/"ENTRY_PLAN.json",pin))
    env=plan["plugin_env"]
    argv=plan["argv"]
    need(plan["arm"]=="B" and env["Q38_WEAVE_MODE"]=="measure"
         and env["PYTHONPATH"]==str(root/"site") and
         env["VLLM_PLUGINS"].split(",")[-1]=="q38_weave"
         and int(argv[argv.index("--max-model-len")+1])==k*1024+512,"deployment")
    need(set(plan["plugin_hashes"])==MODULES,"plugin inventory")
    entries={p:checked(root/"site"/p,h) for p,h in plan["plugin_hashes"].items()}
    for p,data in ((INFO+"METADATA",META),(INFO+"entry_points.txt",HOOK)):
        entries[p]=checked(root/"site"/p,sha256(data).hexdigest())
    return plan,entries


def wheel(payload,k):
    need(k in SITES and set(payload)==MODULES|{INFO+"METADATA",INFO+"entry_points.txt"},
         "wheel inventory")
    items=dict(payload)
    items[INFO+"WHEEL"]=(f"Wheel-Version: 1.0\nGenerator: model-tuning-lab\n"
                         f"Root-Is-Purelib: true\nBuild: {k}\nTag: py3-none-any\n").encode()
    log=io.StringIO()
    write=csv.writer(log,lineterminator="\n")
    for p,data in sorted(items.items()):
        h=base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
        write.writerow((p,"sha256="+h,len(data)))
    write.writerow((INFO+"RECORD","",""))
    items[INFO+"RECORD"]=log.getvalue().encode()
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w") as archive:
        for p,data in sorted(items.items()):
            info=zipfile.ZipInfo(p)
            info.create_system=3
            info.external_attr=0o100644<<16
            archive.writestr(info,data,compress_type=zipfile.ZIP_STORED)
    return out.getvalue()


def build(d,out):
    summary={}
    for k in SITES:
        plan,files=payload(d,k)
        whl=out/f"q38_weave-0.1-{k}-py3-none-any.whl"
        blob=wheel(files,k)
        with whl.open("xb") as f:
            f.write(blob)
        summary[k]=dict(filename=whl.name,sha=sha256(blob).hexdigest(),
                        modules=plan["plugin_hashes"],model_limit=k*1024+512,
                        plugins=plan["plugin_env"]["VLLM_PLUGINS"])
    return summary


if __name__=="__main__":
    os.umask(0o077)
    print(json.dumps(build(Path(sys.argv[1]).resolve(strict=True),
                           Path(sys.argv[2]).resolve(strict=True)),sort_keys=True))

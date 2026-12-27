"""Check both late-intake diagnostics against the independent Q32 native D control."""
from pathlib import Path
import sys
import json
from attribute217 import PIN, CONTROLS, check, digest, read, rows, diff

JOBS=[
    ("tw226-path.J16BLT0O","2cc45e85a75f30bff93d0832a4655cab04770d32ec5c5b35ac3ea4ae989137cd"),
    ("tw228-path.4DH2L8dC","2a9b61e9a978e2a186cc7068e9f09e12e6affb3ad92ee464631db904fd54ee4d")
]


def compare(l):
    path,pin=PIN[71]
    check(digest(l/path)==pin,"source")
    folder,key,_,n=CONTROLS[71]
    rec=l/folder/"auditD.json"
    check(digest(rec)==read(l/path)["receipts"][1],"control digest")
    ref=read(rec)
    check(ref["role"]=="D" and ref["launch"]==key and ref["exact"]==n==384,"control")
    base,table=rows(l/ref["owner"]/"diagnostic")
    out=[]
    for name,pin in JOBS:
        file=l/name/"audit.json"
        check(digest(file)==pin and not (file.parent/"failure.json").exists()
              and read(file.parent/"terminal.json")==dict(formal=False,lossless=False),"source")
        x=read(file)
        f,d=rows(l/x["owner"]/"candidate")
        check([(p["first"],p["request"]) for p in f]==[(p["first"],p["request"]) for p in base]
              and len(d)==len(table)==n,"inputs")
        waves=x["segments"]["waves"]
        check(len(waves)==len(f)==12 and sum(w["size"] for w in waves)==n,"waves")
        out.append(dict(owner=x["owner"],all_steps=base==f,tokens=sum(len(v[0]) for v in d.values()),
                        different=sorted(diff(table,d)),late=sum(w["size"]-w["taken"] for w in waves),
                        max_interval_ns=max(w["max_send_to_decode"] for w in waves)))
    return out


if __name__=="__main__":
    print(json.dumps(compare(Path(sys.argv[1])),sort_keys=True))

"""Reuse independent Q32 native capture for an output stability check.
These three services use the unmodified model math with distinct read-only
diagnostics and scheduling. Not a performance or accuracy benchmark.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

from free26_sse import read,first,check

HERE=Path(__file__).resolve().parent
PINS={
    "tw28-capture.DAkiLSgt":"b57377b56715b528a700c8f10e3f28af4508348d3c5e2db69268fd086c8ea1d9",
    "tw28-la.VdaNQQl5":"3bff5f3948d865875ce8231cfe2a830ba969f3e00fa0a31d502d6a940e62aaf4",
    "tw28-lc.kw5rfOiI":"6aa1221507addab27dcfa169f37e436359da17e7f30cf55acaa74d324ed8567b",
}


def summary(rows):
    check(len(rows)==32,"expected 32 prompts")
    ab=sum(x[0] is None for x in rows)
    ac=sum(x[1] is None for x in rows)
    bc=sum(x[2] is None for x in rows)
    all_equal=sum(not any(x) for x in rows)
    third=sum(x is not None and y is not None for x,y,z in rows)
    distinct=sum(all(bool(i) for i in x) for x in rows)
    check(all(sum(i is not None for i in x)!=1 for x in rows) and
          all_equal+(ab-all_equal)+(ac-all_equal)+third==32,"equivalence")
    return dict(capture_vs_large_order=ab,capture_vs_small_order=ac,
                large_vs_small_order=bc,all_equal=all_equal,neither=third,
                three_distinct=distinct,splits=rows,formal=False,accuracy=False)


def measure(scope):
    check(sha256((HERE/"free26_sse.py").read_bytes()).hexdigest()==
          "ffce11f2f8b2ff643a7244ba306e3b5977c2557771a355cae7f5e8ce980e2b06","reader")
    paths=[]
    for owner,h in PINS.items():
        listing=HERE/(owner+".evidence")
        check(not listing.is_symlink() and sha256(listing.read_bytes()).hexdigest()==h,"evidence list")
        files={line[66:]:line[:64] for line in listing.read_text().splitlines()}
        base=scope/owner
        arm="candidate" if owner.startswith("tw28-capture.") else "Aobs"
        check(base.is_dir() and not base.is_symlink() and
              (base/"exit_code").read_text().strip()=="0","owner")
        paths.append((base,arm,files))
    rows=[]
    for i in range(32):
        parts=[]
        for base,arm,files in paths:
            sub=f"{arm}/client/request-{i:02}"
            for name in ("request.json","receipt.json","response.sse"):
                f=base/sub/name
                check(not f.is_symlink() and sha256(f.read_bytes()).hexdigest()==files[f"./{sub}/{name}"],"file")
            parts.append(read(base/sub,32768))
        check(parts[0][0]==parts[1][0]==parts[2][0],"request")
        a,b,c=(v[1] for v in parts)
        rows.append([first(a,b),first(a,c),first(b,c)])
    return dict(summary(rows),receipts=PINS,entry=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=="__main__":
    print(json.dumps(measure(Path(sys.argv[1])),sort_keys=True,allow_nan=False))

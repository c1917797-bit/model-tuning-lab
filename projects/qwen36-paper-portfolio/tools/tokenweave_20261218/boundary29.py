"""Offline comparison of layer observations with fixed step and input checks."""
import argparse
import json
from pathlib import Path
import witness29 as w
from split29 import check, digest


def compare(left,right):
    check(left["arm"]=="A" and right["arm"] in ("C","P","Z"),"expected original and candidate")
    check(left["owner"]!=right["owner"] and left["binding"]["window"]==right["binding"]["window"]
          and left["binding"]["extra"]==right["binding"]["extra"]==digest(Path(w.__file__)),
          "different admission or witness")
    for run in (left,right):
        check(run["free"] is run["formal"] is False and run["target"]=="request-20"
              and run["extra"]["prior_coverage"],"scope")
    result=w.compare(left["extra"]["probe"],right["extra"]["probe"])
    for name,run in (("native",left),("candidate",right)):
        v=run["compared"]["R"]
        result[name]=dict(owner=run["owner"],strict=run["ordered_exact"],
                          http=v["http"]["measured_exact"],first=v["first"],
                          changed=v["changed"],same_layout=v["gates"]["full_layout"])
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("left",type=Path)
    cli.add_argument("right",type=Path)
    args=cli.parse_args()
    res=compare(*(json.loads(path.read_bytes()) for path in (args.left,args.right)))
    print(json.dumps(res,sort_keys=True,allow_nan=False))
    if not res["comparable"]:
        raise SystemExit(2)

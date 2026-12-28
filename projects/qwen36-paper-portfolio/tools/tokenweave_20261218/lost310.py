"""Read the two frozen verdicts that were not serialized with S307, no new grading rules."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
import json
import sys


def check(l):
    job=l/"tw307-remaining.Kkn8k53Y"
    sys.path.insert(0,str(job))
    import remaining307 as src
    pin="b4df7daf14293ac93c9a9d5eddcf17cae10088e272cc6c532cc5256a3cf6a4f5"
    src.q.checked(job,pin)
    src.q.pin(job/"result122.json","c621d37e1b2222e1cb01ed08331177bc3baa7266cdfbd0b888f54805e210fcd6")
    expected=src.q.read(job/"result122.json")["versus_AB"][0]["frozen_lost"]
    result=[]
    saved=src.s.audit173.audit
    def capture(*args,**kwargs):
        rec=saved(*args,**kwargs)
        for row in rec["scored"]:
            if row["ordinal"] in expected:
                result.append({k:row[k] for k in ("ordinal","correct","missing","finish","length")})
        return rec
    with patch.object(src.s.audit173,"audit",capture),redirect_stdout(StringIO()) as buf:
        src.main("audit",pin,122)
    if (buf.getvalue().encode()!=(job/"result122.json").read_bytes() or
            [r["ordinal"] for r in result]!=expected or any(r["correct"] for r in result)):
        raise ValueError("S307 audit mismatch")
    return dict(records=result,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1])),sort_keys=True))

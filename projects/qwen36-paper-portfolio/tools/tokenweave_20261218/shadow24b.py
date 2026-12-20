"""Audit mixed FLA. Pin the exact bytes emitted with integer position and width keys."""
import json
from pathlib import Path
import shadow24 as s
from state24 import check,private,digest


def decode(path):
    raw=s.p.blob(path)
    doc=json.loads(raw)
    # Both original auditors sorted integer keys *before* serialization.
    # Pin all three actual byte streams, including their original key order.
    expected={"tw24-compare.json":"0c5bf6e0b672303a487418da2141076964b728d82978cdd956c83542e8bc0c7e",
              "tw24-a2-audit.json":"f549a5ffa26d2272a564d2ebe7eb3bf8295bf3779857f93e7ecfcecf6b6f6392",
              "tw24-r2-audit.json":"013fab63736257ac4d1ab6ca90b7bbb2bd2d4ec0dfd770d9b558b90edb6347a5"}
    check(s.st.sha(raw)==expected[path.name] and
          raw==(json.dumps(doc,allow_nan=False)+"\n").encode(),"receipt encoding")
    return doc,s.st.sha(raw)


def audit(opt):
    check(digest(Path(s.__file__))=="816337408e979e9fc45b9347e97d17508d901ec82388d2e9a5b8313f45c9c548",
          "shadow source drift")
    out=private(s.audit,decode=decode,arm=private(s.arm,decode=decode))(opt)
    out["encoding_reader"]=digest(__file__)
    return out


if __name__=="__main__":
    private(s.main,audit=audit)()

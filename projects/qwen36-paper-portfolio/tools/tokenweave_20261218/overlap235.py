"""Verify the overlap observable at HTTP level without inferring engine occupancy."""
import json
from pathlib import Path
import sys
from q64_audit import check,read,digest


def inspect(e,review):
    evidence=read(review)
    rows=[]
    for run in evidence["runs"]:
        path=e/run["owner"]
        home,=[path/k for k in ("native","candidate") if (path/k).is_dir()]
        trace=read(home/"dispatch.json")
        directory=home/"client"
        release=read(directory/"CLIENT_RESULT.json")["release_ns"]
        check([x["key"] for x in trace]==[f"request-{i:02}" for i in range(32)],"keys")
        events=[]
        for x in trace:
            req=directory/x["key"]
            receipt=read(req/"receipt.json")
            check(receipt["request_sha256"]==digest(req/"request.json")==x["body"]
                  and receipt["sse_sha256"]==digest(req/"response.sse"),"request/response")
            first=next(event["received_ns"] for event in receipt["events"] if event["token_ids"])
            check(receipt["submit_ns"]>=release and receipt["submit_ns"]<=x["begin"]<=x["end"]
                  and release<first<=receipt["done_ns"],"timing")
            events.append(first)
        check(sorted(range(32),key=events.__getitem__)==run["order"],"order")
        rows.append(dict(owner=run["owner"],release_to_last_write_ns=trace[-1]["end"]-release,
                         release_to_first_token_ns=min(events)-release,
                         writes_before_first_token=sum(x["end"]<min(events) for x in trace)))
    return dict(review=digest(review),arms=rows,formal=False)


if __name__=="__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])),sort_keys=True))

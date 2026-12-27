"""Did an unchanged stock FIFO under observation reach the idle-collection outcome?"""
from pathlib import Path
import json
import sys
from q64_audit import check, digest, read
from read221 import NAME, ORDER, classify
from capacity223 import bound
from cross213 import TRIAL, rows

REF={122:"8987a683e62be8bea729aa1eb4d80ed081fb6105c8da1116161e65fd6e9db4c0",
     71:"878bf2eff7068eda54eef35e9eb3b065718bdeed0821c71a5460a703ea5db441"}


def late_offsets(trace,packet,offset):
    events=[(x["step"],p) for x in trace for p,_ in x["arrivals"]]
    wave=events[offset:offset+packet["size"]]
    check(len(wave)==packet["size"] and wave,"wave")
    after=wave[0][0]+1
    end,=[x["end"] for x in trace if x["step"]==after]
    late=[p-end for _,p in wave if p>end]
    check(len(late)==packet["late"] and wave[-1][1]-end==packet["last_put_minus_return_ns"]
          and sum(k<=after for k,_ in wave)==packet["cumulative_second"],"arrival binding")
    return late


def compare(l,report,pin):
    check(digest(report)==pin,"timing report")
    result=[]
    for i,stage in zip(ORDER,read(report)["stages"],strict=True):
        first=l/NAME/f"audit32-{i}.json"
        second=l/TRIAL/f"audit32-{i}.json"
        check(i==stage["index"] and digest(first)==stage["receipt"] and digest(second)==REF[i],"audits")
        observed,prior=[l/read(a)["owner"]/"candidate" for a in (first,second)]
        x,a=rows(observed)
        y,b=rows(prior)
        check(a.keys()==b.keys() and len(a)==(90 if i==122 else 384),"population")
        file=observed/"arrival.jsonl"
        check(digest(file)==read(first)["trace"],"trace")
        trace=list(map(json.loads,file.read_text().splitlines()))
        packets=[]
        offset=0
        for f,g,t in zip(x,y,stage["timing"]["packets"],strict=True):
            j=f["first"]
            path=observed/f"batch-{j:05d}"/"REQUEST.json"
            sizes=list(map(len,read(path)["prompt"]))
            check(f["request"]==g["request"] and j==g["first"]==t["first"]
                  and t["size"]==len(sizes),"inputs")
            capacity=bound(sizes,f["steps"],f["gap"])
            ids=range(j,j+len(sizes))
            packets.append(dict(first=j,late_ns=late_offsets(trace,t,offset),frontier=classify(t),volume=capacity,
                at_limit=None if capacity is None else capacity["observed"]==capacity["capacity"],
                same_steps=f["steps"]==g["steps"],different=sum(a[k]!=b[k] for k in ids)))
            offset+=len(sizes)
        result.append(dict(index=i,size=len(a),packets=packets,
                           different=sum(a[k]!=b[k] for k in a),same_frames=x==y))
        check(result[-1]["different"]==sum(p["different"] for p in packets),"count")
    return dict(observed_vs_idle=result,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(compare(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]),sort_keys=True))

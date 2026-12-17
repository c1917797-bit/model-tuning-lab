"""Generate trace identities and diagnostic release permutations from frozen evidence."""
import hashlib
import json
from pathlib import Path
import sys


def main():
    source, a, b, out = map(Path, sys.argv[1:])
    assert hashlib.sha256(source.read_bytes()).hexdigest()=="d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99"
    packet=json.loads(source.read_bytes())
    prompts={f"request-{k:02}":r for k,r in enumerate(packet["requests"])}
    def load(arm):
        return {key:json.loads((arm/"client"/key/"receipt.json").read_bytes()) for key in prompts}
    native=load(a)
    trial=load(b)
    def order(rows):
        return sorted(rows,key=lambda k:next(r["received_ns"] for r in rows[k]["events"] if r["token_ids"]))
    def digest(ids):
        return hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
    data=dict(oldA=order(native),oldB=order(trial),lookup={},targets={})
    for key, ids in prompts.items():
        data["lookup"][digest(ids)]=key
        if key[-2:] in ("00","14","17","22","23"):
            x,y=[r[key]["output_token_ids"] for r in (native,trial)]
            i=next(i for i in range(len(x)) if x[i]!=y[i])
            data["targets"][key]=[i+1,x[i],y[i]]
    assert len(data["lookup"])==32 and len(data["targets"])==5
    with out.open("x") as f:
        json.dump(data,f,sort_keys=True)
    print(data["targets"])


if __name__=="__main__":
    main()

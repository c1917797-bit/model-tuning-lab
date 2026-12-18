"""Export order and admission cohorts only. No generated tokens enter the reference."""
import json
from pathlib import Path
import sys
from stage_aligned import register
from compare_long import test, protocol


def extract(b):
    labels={x["index"] for x in protocol()}
    batch=[]
    for rank in range(4):
        groups=[]
        seen=set()
        # Two serial warm-up calls. The next 8 new request IDs are the wave.
        for line in (b/f"observe/events-{rank}.jsonl").read_bytes().splitlines():
            entry=json.loads(line)
            if entry["event"]!="sample":
                continue
            new=[]
            for row in entry["rows"]:
                if row["id"] in seen:
                    continue
                seen.add(row["id"])
                if len(seen)<=2:
                    test(row["q"]==30,"expected cold and hot")
                    continue
                test((row["start"],row["n"])==(16384,16384),"noncanonical suffix")
                new.append(row["q"])
            if new:
                groups.append(new)
            if len(seen)>=10:
                break
        test(sorted(sum(groups,[]))==sorted(labels),"incomplete wave")
        batch.append(groups)
    test(batch.count(batch[0])==4,"inconsistent wave order")
    return batch[0]


def observer(base):
    return (base/"compare_trace.py").read_text()+(base/"cohort_gate.py.inc").read_text()


if __name__=="__main__":
    src,dest=map(Path,sys.argv[1:])
    plan=extract(src)
    base=Path(__file__).resolve().parent
    code=observer(base)
    compile(code,"compare_trace.py","exec")
    dest.mkdir()
    register(dest)
    (dest/"compare_trace.py").write_text(code)
    for name in ("compare_long.py","hypic_auto_service.py","run_long.sh"):
        (dest/name).write_bytes((base/name).read_bytes())
    (dest/"geometry.json").write_text(json.dumps(plan)+"\n")
    print(plan)

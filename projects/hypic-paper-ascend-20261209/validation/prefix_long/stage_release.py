"""Create an isolated candidate service with controlled C8 order, without reference outputs."""
import json
from pathlib import Path
import sys
from stage_aligned import register, sources
from stage_cohort import extract


def release_sources(base):
    src=sources(base)
    client=src["compare_long.py"]
    i=client.index('    if arm=="B":\n        for row in rows:')
    j=client.index('    (folder/"complete")',i)
    src["compare_long.py"]=client[:i]+client[j:]
    src["compare_trace.py"]+=(base/"release_gate.py.inc").read_text()
    return src


if __name__=="__main__":
    src,dest=map(Path,sys.argv[1:])
    plan=extract(src)
    base=Path(__file__).resolve().parent
    dest.mkdir()
    register(dest)
    for name,value in release_sources(base).items():
        compile(value,name,"exec")
        (dest/name).write_text(value)
    (dest/"run_long.sh").write_bytes((base/"run_long.sh").read_bytes())
    (dest/"geometry.json").write_text(json.dumps(plan)+"\n")
    print(plan)

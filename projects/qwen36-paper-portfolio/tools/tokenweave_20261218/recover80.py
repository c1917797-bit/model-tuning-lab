"""S80 closed owners only. Preserve and reproduce the original JSON rejection."""
from pathlib import Path
import json
import re
import sys
import audit80
from piece80 import read,need


PREFIX=(
    "[__init__.py:52] Available plugins for group vllm.platform_plugins:",
    "[__init__.py:54] - ascend -> vllm_ascend:register",
    "[__init__.py:57] All plugins in this group will be loaded. Set `VLLM_PLUGINS` to control which plugins to load.",
    "[__init__.py:272] Platform plugin ascend is activated",
    "[platform.py:74] Breakable CUDAGraph on Ascend is opt-in; using VLLM_USE_BREAKABLE_CUDAGRAPH=0.",
)


def parse(blob):
    try:
        json.loads(blob)
    except json.JSONDecodeError as exc:
        need(exc.pos==0 and exc.msg=="Expecting value","different JSON refusal")
    else:
        raise ValueError("unreproduced JSON refusal")
    lines=blob.decode("utf8").split("\n")
    need(len(lines)==7 and lines[-1]=="","unexpected stdout")
    for line,expected in zip(lines[:5],PREFIX,strict=True):
        need(re.fullmatch(r"INFO [0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2} ",line[:20])
             and line[20:]==expected,"runtime log prefix")
    obj=json.loads(lines[5])
    need(json.dumps(obj,allow_nan=False,sort_keys=True)==lines[5],"ambiguous receipt")
    return obj


def recover(j,owner,folder,rank,pin):
    code=read(owner/"exit_code")
    log=read(j/"relay80"/f"log-{rank}")
    need(code in (b"0\n",b"2\n") and read(j/"relay80"/"exit")==b"1\n" and
         read(j/"relay80"/f"audit-{rank}.json")==b"" and
         b"json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)" in log
         and owner.name.startswith(f"tw80-f1-r{rank}.physical-{rank+2}.") and
         folder.name==f"private79-r{rank}","owner or refusal")
    doc=parse(read(owner/"piece80.json"))
    info=audit80.check_run(doc,folder,rank,pin)
    need(info["exact"]==(code==b"0\n") and len(info["cases"])==5 and
         [x["step"] for x in info["cases"]]==[531,563,781,782,797],"result vs service or exit")
    return info


if __name__=="__main__":
    j,owner,folder,rank,pin=sys.argv[1:]
    result=recover(Path(j),Path(owner),Path(folder),int(rank),pin)
    print(json.dumps(result,sort_keys=True,allow_nan=False))

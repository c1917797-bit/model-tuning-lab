"""Same native vLLM flags on each arm. No injected order or output replay."""
from pathlib import Path
import sys
from stage_free import free_sources, materialize


def fixed_sources(base, strict=True):
    src=free_sources(base)
    client=src["compare_long.py"].replace('("first","native","second","control")','("first","second")')
    client=client.replace('        if phase in ("native","control"):\n            msg["cache_salt"]="hypic-diagnostic-bypass"\n','')
    src["compare_long.py"]=client
    launcher=src["hypic_auto_service.py"]
    marker='    cmd.extend(["--long-prefill-token-threshold","16384"])'
    launcher=launcher.replace(marker,marker+'\n    cmd[cmd.index("--enable-chunked-prefill")]="--no-enable-chunked-prefill"')
    if strict:
        launcher=launcher.replace('HCCL_DETERMINISTIC="true"','HCCL_DETERMINISTIC="strict"')
    if ('--no-enable-chunked-prefill' not in launcher or 'cache_salt' in client
        or ('HCCL_DETERMINISTIC="strict"' in launcher)!=strict):
        raise RuntimeError("launcher mismatch")
    src["hypic_auto_service.py"]=launcher
    return src


if __name__=="__main__":
    base=Path(__file__).resolve().parent
    dest=Path(sys.argv[1])
    materialize(base,dest,fixed_sources(base,strict="--original-hccl" not in sys.argv))

"""On-host free-order diagnosis. Do not copy staged order or answer data."""
from pathlib import Path
import sys
from stage_aligned import register, sources


def free_sources(base):
    src=sources(base)
    client=src["compare_long.py"]
    i=client.index("    with ThreadPoolExecutor")
    j=client.index('    (folder/"complete")',i)
    src["compare_long.py"]=client[:i]+'''    for phase in ("first","native","second","control"):
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda row:send(row,phase),rows))
'''+client[j:]
    src["compare_long.py"]=src["compare_long.py"].replace('if phase=="ref":',
        'if phase in ("native","control"):')
    trace=src["compare_trace.py"]
    marker="    forward=NPUModelRunner._model_forward"
    trace=trace.replace(marker,(base/"observe_gdn.py.inc").read_text()+"\n"+marker)
    trace=trace.replace("        result=forward(self,*args,**kwargs)",'''        nonlocal runner
        runner=self
        try:
            result=forward(self,*args,**kwargs)
        finally:
            runner=None''')
    if 'GDN._forward_core=see' not in trace or 'nonlocal runner' not in trace:
        raise ValueError("observer installation")
    src["compare_trace.py"]=trace
    return src


def materialize(base,dest,files):
    dest.mkdir()
    register(dest)
    for name,value in files.items():
        compile(value,name,"exec")
        (dest/name).write_text(value)
    (dest/"run_long.sh").write_bytes((base/"run_long.sh").read_bytes())


if __name__=="__main__":
    base=Path(__file__).resolve().parent
    materialize(base,Path(sys.argv[1]),free_sources(base))

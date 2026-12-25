import json,os,queue,sys
from pathlib import Path
from types import SimpleNamespace
from vllm.plugins import load_general_plugins
from vllm.v1.engine import core
load_general_plugins()
assert getattr(core.EngineCoreProc._process_input_queue,"_burst193",False)
q=queue.Queue()
add=core.EngineCoreRequestType.ADD
class Intake:
    _process_input_queue=core.EngineCoreProc._process_input_queue
    scheduler=SimpleNamespace(get_request_counts=lambda:(1,9),max_num_running_reqs=32)
    input_queue=q
    seen=[]
    def is_running(self):return True
    def has_work(self):return True
    def _handle_client_request(self,k,arg):self.seen.append(arg)
c=Intake()
c._process_input_queue()
r=json.loads(Path(os.environ["Q193_TRACE"]).read_text())
assert r["waiting"]==9 and r["added"]==0 and r["running"]==1
print(json.dumps(dict(registered=True,source=sys.modules["q193_burst"].__file__,trigger=r)))

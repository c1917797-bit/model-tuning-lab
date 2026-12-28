"""Conditional cold arrival check using the installed queue method, without a model."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import queue
import sys
from types import SimpleNamespace
import cold305


CORE = "268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5"
CLOSED = "07c924ae0e9b1aec42b5b5be0f06b1010d159b88f6dfefb093eb6dd882820499"


def check(ok,why):
    if not ok:
        raise ValueError(why)


def simulate(method, intake, prompts, width):
    # Only the queue method is real. Replace model, scheduler and transport.
    class Engine:
        process_input_queue_block = True
        _process_input_queue = method

        def __init__(self):
            self.input_queue = queue.Queue()
            self.aborts_queue = queue.Queue()
            self.requests = []
            self.scheduler = SimpleNamespace(get_request_counts=lambda:(0,len(self.requests)))
            self._weave_intake = intake["_Intake"]()
            self._weave_intake.block = 896

        def is_running(self):
            return True

        def has_work(self):
            return bool(self.requests)

        def _notify_idle_state_callbacks(self):
            pass

        def _handle_client_request(self,kind,pair):
            check(kind=="ADD","unexpected")
            self.requests.append(pair[0].number)

        def _process_engine_step(self):
            return self._weave_intake.active

        def process_input_sockets(self,*args,**kwargs):
            raise AssertionError("no sockets")

    intake["_install"](Engine,"ADD")
    engine = Engine()
    rows = [("ADD",(SimpleNamespace(prompt_token_ids=p,num_prompt_tokens=len(p),number=i,
                                    client_index=0),None)) for i,p in enumerate(prompts)]
    for row in rows[:width]:
        engine.input_queue.put(row)
    engine._process_input_queue()
    first = len(engine.requests)
    active = engine._process_engine_step()
    pending = engine.input_queue.qsize()
    for row in rows[width:]:
        engine.input_queue.put(row)
    engine._process_input_queue()
    check(engine.requests==list(range(32)) and engine.input_queue.empty() and pending==width-first,"FIFO")
    return dict(first=first,active=active,deferred=pending,delivered=len(engine.requests))


def audit(core,plugin,job):
    check(sha256(core.read_bytes()).hexdigest()==CORE, "vllm core")
    tree = ast.parse(core.read_bytes())
    node, = [v for v in ast.walk(tree) if isinstance(v,ast.FunctionDef) and v.name=="_process_input_queue"]
    env = {"queue":queue}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(core),"exec"),env)
    raw = plugin.read_bytes()
    variant = cold305.derive(raw)
    check(sha256((job/"result32.json").read_bytes()).hexdigest()==CLOSED,"sealed service")
    summary = json.loads((job/"result32.json").read_bytes())
    directory = job.parent/summary["owner"]
    check(sha256((directory/"candidate.sha256").read_bytes()).hexdigest()==summary["manifest"],"manifest")
    path = directory/"candidate/batch-01995/REQUEST.json"
    h = sha256(path.read_bytes()).hexdigest()
    check(sum(line.split()[0]==h and line.endswith("batch-01995/REQUEST.json") for line in
              (directory/"candidate.sha256").read_text().splitlines())==1,"request binding")
    prompts = json.loads(path.read_bytes())["prompt"]
    check(len(prompts)==32 and summary["prefill"][0]==[2,19,11] and
          summary["versus_AB"][0]["prefill"][0]==[1,19,12],"original divergence")
    widths = {}
    for key,source in (("rc2",raw),("cold",variant)):
        mod = {}
        exec(compile(source,"intake.py","exec"),mod)
        widths[key] = [simulate(env["_process_input_queue"],mod,prompts,n) for n in range(1,33)]
    check([x["first"] for x in widths["rc2"]]==list(range(1,33)) and
          all(x["first"]==1 and x["active"]==(i>0) for i,x in enumerate(widths["cold"])),"counterfactual")
    return dict(hypothetical_ready_depths=[1,32], actual_queue_depth_unknown=True,
                both_FIFO=True, input_sha256=h, cold=sha256(variant).hexdigest(),
                ready_two={k:v[1] for k,v in widths.items()},
                native_core=CORE, deployed=False, model_executed=False, accepted=False)


if __name__=="__main__":
    print(json.dumps(audit(*map(Path,sys.argv[1:])),sort_keys=True))

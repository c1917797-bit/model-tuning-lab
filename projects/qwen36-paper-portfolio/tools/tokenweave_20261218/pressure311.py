"""Isolated test fixture. Introduce a pair arriving before the first drain completes.

Neither upstream scheduler nor the installed Weave package reads a reference.
Only the initial two ordinary ADDs are coupled. The rest are released at
entry to the first engine step. No production service should load this file.
"""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event


CORE = "268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5"


def require(x,msg):
    if not x:
        raise RuntimeError(msg)


def stamp(tokens):
    return sha256(json.dumps(list(tokens),separators=(",",":")).encode()).hexdigest()


def install(cls,add,emit):
    prep=cls.preprocess_add_request
    handle=cls._handle_client_request
    step=cls._process_engine_step
    if getattr(prep,"_pair311",False):
        return
    release=Event()
    pair=[]
    active=False

    @wraps(prep)
    def intake(self,req):
        if not release.is_set():
            if len(pair)==2:
                require(release.wait(15),"third arrival timeout")
            else:
                pair.append(stamp(req.prompt_token_ids))
        return prep(self,req)

    @wraps(handle)
    def client(self,kind,value):
        nonlocal active
        ret=handle(self,kind,value)
        if kind==add and not active and not release.is_set():
            active=True
            box=self.input_queue
            with box.not_empty:
                require(box.not_empty.wait_for(lambda:len(box.queue)>0,timeout=15),"second arrival timeout")
                require(len(box.queue)==1 and box.queue[0][0]==add,"control inside initial pair")
                peer=box.queue[0][1][0]
            require(pair==[stamp(t.prompt_token_ids) for t in (value[0],peer)],"input mismatch")
        return ret

    @wraps(step)
    def launch(self,*args,**kwargs):
        if not active or release.is_set():
            return step(self,*args,**kwargs)
        running,pending=self.scheduler.get_request_counts()
        left=self.input_queue.qsize()
        require(running==0 and pending in (1,2) and pending+left==2,"initial accounting")
        state=self._weave_intake
        record=dict(pid=os.getpid(),h=list(pair),first=pending,left=left,
                    solo=state.solo,cold=getattr(state,"cold",False))
        release.set()
        result=step(self,*args,**kwargs)
        record["activated"]=getattr(state,"cold_activated",False)
        emit(record)
        return result

    intake._pair311=True
    cls.preprocess_add_request=intake
    cls._handle_client_request=client
    cls._process_engine_step=launch


def register():
    if "q311_pair" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    import q38_weave
    q38_weave.register()
    from vllm.v1.engine import core
    cls=core.EngineCoreProc
    require(sha256(Path(core.__file__).read_bytes()).hexdigest()==CORE and
            getattr(cls.process_input_sockets,"_weave_receiver",False),"core")
    def emit(row):
        with (Path(os.environ["Q311_TRACE"])).open("x",encoding="utf-8") as f:
            f.write(json.dumps(row,sort_keys=True)+"\n")
    install(cls,core.EngineCoreRequestType.ADD,emit)

"""First actual dispatch boundary in the S311 pair fixture. No prompts or answers saved."""
from functools import wraps
import json
import os
from pathlib import Path
import sys
import q311_pair as pressure


def register():
    if "q315_route" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    pressure.register()
    from vllm.v1.engine import core
    from q38_weave import intake
    cls=core.EngineCoreProc
    old=cls._handle_client_request
    if getattr(old,"_route315",False):
        return
    add=core.EngineCoreRequestType.ADD
    path=Path(os.environ["Q315_ROUTE"])
    seen=False

    @wraps(old)
    def client(self,kind,value):
        nonlocal seen
        if seen:
            return old(self,kind,value)
        caller=sys._getframe(1)
        route=[]
        for _ in range(5):
            if caller is None:
                break
            route.append([caller.f_globals["__name__"],caller.f_code.co_name,caller.f_lineno])
            caller=caller.f_back
        first=kind==add
        row=dict(pid=os.getpid(),kind=kind.name,call=route,
                 registered=getattr(self,"_weave_intake",None) is not None,
                 blocking=self.process_input_queue_block,running=self.is_running(),work=self.has_work())
        ret=old(self,kind,value)
        if first:
            seen=True
            state=getattr(self,"_weave_intake",None)
            if state is not None:
                block=state.block
                pair=intake._short_key(value[0],block)
                head=self.input_queue
                with head.mutex:
                    second=head.queue[0][1][0] if head.queue and head.queue[0][0]==add else None
                row.update(block=block,short_key=pair is not None,latest=state.short.last_pair is not None,
                           same=getattr(second,"client_index",None)==getattr(value[0],"client_index",None),
                           req_type=type(value[0].client_index).__name__,registered_after=True,
                           counts=list(self.scheduler.get_request_counts()),abort=not self.aborts_queue.empty(),
                           peer=intake._cold_neighbor(head,add,(kind,value),pair,block),
                           width=head.qsize(),recent=state.seen)
        with path.open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,sort_keys=True)+"\n")
        return ret
    client._route315=True
    cls._handle_client_request=client

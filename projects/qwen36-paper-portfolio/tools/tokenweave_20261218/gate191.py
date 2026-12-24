"""Input-only control for one isolated native MMLU diagnostic. Never load in A or B."""
from hashlib import sha256
import json
import os
from pathlib import Path

CORE="268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5"


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def stamp(tokens):
    return sha256(json.dumps(list(tokens),separators=(",",":")).encode()).hexdigest()


def groups(prompts,steps):
    out=[]
    i=0
    for n,c,d,g in steps:
        batch=prompts[i:i+n]
        require(n>0 and len(batch)==n and sum(map(len,batch))==c and d==i and g==2*d,
                "not whole sequential prompts")
        out.append([stamp(p) for p in batch])
        i+=n
    require(i==len(prompts)==32 and len(out)==3 and len(out[0])==1,"packet")
    return out


def attach(cls,kind,plan,emit):
    if getattr(cls,"_q191",False):
        return
    original=cls._handle_client_request
    poll=cls._process_input_queue

    def drain(self):
        state=self._q191_state
        packet,pos,held=state
        hashes=plan[packet][pos]
        require(len(held)>=len(hashes),"missing requests")
        for _ in hashes:
            original(self,kind,held.pop(0))
        emit(dict(packet=packet,step=pos,n=len(hashes),pid=os.getpid()))
        if held:
            state[1]+=1
        else:
            require(pos+1==len(plan[packet]),"incomplete admission")
            state[:]=[packet+1,0,[]]

    def intake(self,t,msg):
        if t!=kind:
            return original(self,t,msg)
        if not hasattr(self,"_q191_state"):
            self._q191_state=[0,0,[]]
        packet,pos,held=self._q191_state
        require(packet<len(plan) and pos==0,"unexpected extra request")
        expected=[x for group in plan[packet] for x in group]
        require(stamp(msg[0].prompt_token_ids)==expected[len(held)],"input order")
        held.append(msg)
        if len(held)==len(expected):
            drain(self)

    def advance(self):
        state=getattr(self,"_q191_state",None)
        if state and state[1] and self.is_running():
            drain(self)
        return poll(self)

    cls._handle_client_request=intake
    cls._process_input_queue=advance
    cls._q191=True


def register():
    if "q191_gate" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    from vllm.v1.engine import core
    require(sha256(Path(core.__file__).read_bytes()).hexdigest()==CORE,"unexpected engine")
    folder=Path(os.environ["Q191_CONTROL"])
    raw=(folder/"input.json").read_bytes()
    require(sha256(raw).hexdigest()==os.environ["Q191_INPUT_SHA"],"input digest")
    def emit(row):
        with (folder/"admission.jsonl").open("a") as sink:
            print(json.dumps(row,sort_keys=True),file=sink)
    attach(core.EngineCoreProc,core.EngineCoreRequestType.ADD,json.loads(raw),emit)

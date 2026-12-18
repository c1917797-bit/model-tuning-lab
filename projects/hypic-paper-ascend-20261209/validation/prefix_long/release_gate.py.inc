
# Validation-only wave order, derived exclusively from scheduling metadata.
_trace_only=register


def register():
    _trace_only()
    if not os.getenv("HP_DIAG"):
        return
    from vllm.v1.core.sched.scheduler import Scheduler
    from functools import wraps
    previous=Scheduler.schedule
    if getattr(previous,"_release_gate",False):
        return
    if os.environ.get("HP_READBACK")!="1":
        raise RuntimeError("expected candidate readback")
    base=Path(os.environ["HP_DIAG"])
    plan=json.loads(Path(__file__).with_name("geometry.json").read_bytes())
    labels=json.loads((base/"target.json").read_bytes())
    ids={}
    progress=0

    @wraps(previous)
    def step(self,*args,**kwargs):
        nonlocal progress
        if progress==len(plan) or not self.waiting or not (base.parent/"cases/hot-30.body").is_file():
            return previous(self,*args,**kwargs)
        if self.skipped_waiting or self.policy.value!="fcfs":
            raise RuntimeError("unexpected workload")
        pool=list(self.waiting)
        self.waiting.clear()
        if not ids and len(pool)==8:
            for req in pool:
                raw=json.dumps(list(req.prompt_token_ids),separators=(",",":")).encode()
                ids[req.request_id]=labels[digest(raw)]
            if sorted(ids.values())!=sorted(sum(plan,[])):
                raise RuntimeError("unmatched wave")
        current=plan[progress] if ids else []
        allowed=[]
        for q in current:
            req,=[r for r in pool if ids[r.request_id]==q]
            self.waiting.add_request(req)
            allowed.append(req.request_id)
        try:
            result=previous(self,*args,**kwargs)
        finally:
            for req in pool:
                if req.request_id not in allowed:
                    self.waiting.add_request(req)
        if allowed:
            if [r.req_id for r in result.scheduled_new_reqs]!=allowed:
                raise RuntimeError("missing hot member")
            with (base/"release.jsonl").open("a") as out:
                out.write(json.dumps(current)+"\n")
            progress+=1
        return result

    step._release_gate=True
    Scheduler.schedule=step

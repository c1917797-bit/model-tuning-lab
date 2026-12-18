
# Only appended to the native diagnostic observer. No HYPIC code is loaded.
_observe_only = register


def register():
    _observe_only()
    if not os.getenv("HP_DIAG"):
        return
    from vllm.v1.core.sched.scheduler import Scheduler
    from functools import wraps
    previous=Scheduler.schedule
    if getattr(previous,"_geometry_gate",False):
        return
    if os.environ.get("HP_READBACK")!="0" or os.getenv("X_PREFIX_DIR"):
        raise RuntimeError("native-only diagnostic gate")
    base=Path(os.environ["HP_DIAG"])
    groups=json.loads(Path(__file__).with_name("geometry.json").read_bytes())
    order=sum(groups,[])
    labels=json.loads((base/"target.json").read_bytes())
    if len(set(order))!=8 or sorted(order)!=sorted(labels.values()):
        raise RuntimeError("geometry does not match prompts")
    ids={}
    progress=0
    ready=False

    @wraps(previous)
    def step(self,*args,**kwargs):
        nonlocal progress,ready
        if progress>=8+len(groups) or not (base.parent/"cases/split-30.body").is_file():
            return previous(self,*args,**kwargs)
        if not ready and len(self.waiting)==8:
            if self.skipped_waiting or self.running or self.policy.value!="fcfs":
                raise RuntimeError("unexpected scheduling policy or live workload")
            pool=list(self.waiting)
            for req in pool:
                raw=json.dumps(list(req.prompt_token_ids),separators=(",",":")).encode()
                ids[req.request_id]=labels[digest(raw)]
            if sorted(ids.values())!=sorted(order):
                raise RuntimeError("missing wave members")
            pool.sort(key=lambda req:order.index(ids[req.request_id]))
            self.waiting.clear()
            for req in pool:
                self.waiting.add_request(req)
            ready=True
        reserve=self._reserve_prefill_lookahead
        saved=vars(self).get("_reserve_prefill_lookahead")
        expect=[] if not ready else ([order[progress]] if progress<8 else groups[progress-8])
        at=0 if progress<8 else 16384
        admitted=[]
        def gate(req,start,count):
            n=reserve(req,start,count)
            if start>=32768:
                return n
            if not ready or start!=at or ids[req.request_id] not in expect:
                return 0
            if n!=16384:
                raise RuntimeError("unexpected native chunk length")
            admitted.append(req.request_id)
            return n
        self._reserve_prefill_lookahead=gate
        try:
            result=previous(self,*args,**kwargs)
        finally:
            if saved is None:
                del self._reserve_prefill_lookahead
            else:
                self._reserve_prefill_lookahead=saved
        if ready and admitted:
            accepted=[ids[k] for k in admitted if result.num_scheduled_tokens.get(k)==16384]
            if accepted!=expect:
                raise RuntimeError("failed native cohort admission")
            with (base/"admission.jsonl").open("a") as out:
                out.write(json.dumps([at,accepted])+"\n")
            progress+=1
        return result

    step._geometry_gate=True
    Scheduler.schedule=step

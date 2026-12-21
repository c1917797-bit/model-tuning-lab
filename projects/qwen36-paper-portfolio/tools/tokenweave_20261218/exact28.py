"""Step 823 native FIA: full slot-11 KV and mask, synchronized first repeat.

Run via MAIN with the drift28 arguments. No changes to the first score output.
The added stream fences and larger snapshot coverage intervene jointly. Passing
does not establish which changed the outcome, or guarantee a future schedule.
"""
import drift28 as prior
from drift28 import HERE,t,w,digest,private,check,LAYERS

PINS={"drift28.py":"e8466b7929fcc00118cb7e7446b2865c8c0d63900c4a463c5c29a1e368158a6a",
      "drift28_probe.py":"ca5cc017ee36dd46d7e13d261843c0e05dd9db1752a14bc6295f8294408d9341"}
FENCES=["before_repeat_1","after_repeat_1"]


def render(prompt):
    for k,h in PINS.items():
        check(digest(HERE/k)==h,"exact28 source drift "+k)
    original=prior.render(prompt)
    body=w.free21.patch(original,w.sha(original),[
        ("frame=_snapshot28(t,kw,self.layer in (23,35))","frame=_snapshot28(t,kw,True)"),
        ("        self.host=[]\n        self.pre=None",
         "        self.host=[]\n        self.pre=None\n        self.fences=[]\n        self.offloads=0"),
        ("        self.host.append((event,(meta,refs,local,capacity,versions)))",
         "        event.synchronize()\n"
         "        self.offloads+=1\n"
         "        self.host.append((event,(meta,refs,local,capacity,versions)))"),
        ('            _error26(self.report,"input_snapshot28",exc)',
         '            self.pre=None\n'
         '            _error26(self.report,"input_snapshot28",exc)'),
        ("    def wrap(self,op):\n        def replay(**kw):\n"
         "            self.calls+=1\n"
         "            if self.calls==1:\n"
         "                self.capture(kw)\n"
         "            result=op(**kw)\n"
         "            if self.calls==1:\n"
         "                self.capture(kw)\n"
         "            return result\n"
         "        return replay",
         '''    def fence(self,label):
        stream=self.t.npu.current_stream()
        stream.synchronize()
        self.fences.append([label,bool(stream==self.stream)])

    def wrap(self,op):
        def replay(**kw):
            self.calls+=1
            if self.calls==1:
                self.capture(kw)
                self.fence("before_repeat_1")
            result=op(**kw)
            if self.calls==1:
                self.fence("after_repeat_1")
                self.capture(kw)
            return result
        return replay'''),
        ("        for event,_ in self.host:\n            event.synchronize()",
         '        _check21(self.offloads==3 and len(self.fences)==2,"exact28 offloads")'),
        ("same_stream=self.same,events=3,snapshots=records,output_pairs=hashes)",
         "same_stream=self.same,events=3,snapshots=records,output_pairs=hashes,\n"
         "                    fences=self.fences,offloads=self.offloads)")])
    compile(body,"<tw_observe.exact28>","exec")
    return body


def setup(helpers,workspace):
    a,control,p=private(prior.setup,render=render)(helpers,workspace)
    for ctx in (a,p):
        ctx.binding.pop("drift28_tail_pages")
        ctx.binding.update(drift28_full=LAYERS,exact28_sources=PINS,
                           exact28_fences=FENCES,exact28_completed_offloads=3)
    return a,control,p


expected=private(t.expected,__file__=__file__)
_inspect=private(prior.inspect,FULL=LAYERS)


def inspect(point,item,lengths,positions):
    fences=point.get("fences")
    check(point.get("offloads")==3 and isinstance(fences,list) and len(fences)==2 and
          all(isinstance(z,list) and len(z)==2 and z[0]==k and type(z[1]) is bool
              for k,z in zip(FENCES,fences)),"first-repeat synchronization")
    obs=_inspect(point,item,lengths,positions)
    check(obs["full_slot11_kv"] and obs["kv_start"]==0,"full coverage")
    obs.update(fences=fences,offloads=3)
    obs["sampled_inputs_stable"]=obs["sampled_inputs_stable"] and all(z[1] for z in fences)
    return obs


def coverage(point):
    if not point["drift28_complete"]:
        return False
    ranks=point.get("ranks",[])
    return len(ranks)==4 and all([x["layer"] for x in rank.get("drift28",[])]==LAYERS
            and all(x["full_slot11_kv"] and x["kv_start"]==0 and x["offloads"]==3
                    and [v[0] for v in x["fences"]]==FENCES for x in rank["drift28"])
            for rank in ranks)


fetch=private(prior.fetch,inspect=inspect)


def audit(opt,a,control,p):
    doc=private(prior.audit,expected=expected,fetch=fetch)(opt,a,control,p)
    entries=doc["dispatch"]
    check(set(entries)==({"A","P"} if opt.parent_owner else {opt.arm}),"arm inventory")
    doc["exact28_coverage"]=all(coverage(point) for point in entries.values())
    doc["replay_exact"]=doc["replay_exact"] and doc["exact28_coverage"]
    doc["scope"]=("All 16 attention layers, all Q, positions, active block indices, mask and "
                  "slot 11 full logical KV. Three captures around original and first repeat. "
                  "Each copy completes before the next capture. Current stream synchronized "
                  "before and after repeat 1. No other-slot KV, timing or causal claim. "
                  "Missing inference version counters are unknown.")
    return doc


if __name__=="__main__":
    private(t.main,__file__=__file__,setup=setup,expected=expected,audit=audit)()

"""Read one Q32 request's rank-zero logits on 826..828, under the original order.

In D/tw19wd use {plan,run,audit} {P,B} --helpers D/pressure02 --workspace W.
Only audit needs --owner. For the pair add --parent-owner P_OWNER to audit B.
Only run consumes devices. One MAIN owner per arm. Never a timing run.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import free21
import score21
import native25 as n
from native25 import old,s,base,check,sha,digest,blob,private,FC,KEY,POSITION,STEP

HERE=Path(__file__).resolve().parent
SOURCES={
    "witness26_probe.py":"1b8dbb3fd42ae60cf7fb60064b4d5e1641971922e4560dbb99f1b67a01874046",
    "mask21_probe.py":"9ed25b4e558f30c2515a1e701d6d4c821b4e64325700414ce2756187c2bcb1ca",
    "score21.py":"309fcd7129000f5b76eb591703d6a63b5b7706d5176a1223a920d5c6ca0aaf40",
    "native25.py":"178940d9987c4c71b6dbe4974d2c57efd60a7d1ae605571662c1383e706cca1b",
    "order24.py":n.ORDER,"stack_order22.py":old.ENTRY}
REPORTS={"tw25-po-audit.json":n.REPORT,
         "tw25-na-audit.json":"ea97ffbae2e42d87f913961607d21d06bdc1926d94843e375486cb455ad33c17",
         "tw22-so32-audit.json":"13962b853fceee630c9e02bb8e4a1a95defb8ea24141196ff63d0f5c9f4dbb94"}
OWNERS={"P":"tw22-so32.2l5cJgF3","B":n.B,"A1":n.A1,"A2":"tw25-na.yRAsD4M9"}
STEPS=(826,827,828)
OBS=s.free.obs
AROUND="""        selected26=None
        token26=None
        if rank==0 and serial+1 in _STEPS26:
            for slot26,row26 in enumerate(rows):
                if row26[0]==_PROMPT26:
                    selected26=_Witness26(slot26,logits,counts,meta)
                    if counts[slot26]:
                        _install21()
                        token26=_scope21.set(selected26)
                    break
        try:
            out = old(self,logits,spec_decode_metadata)
        finally:
            if token26 is not None:
                _scope21.reset(token26)
"""


def render(prompt):
    check(len(prompt)==64 and bytes.fromhex(prompt).hex()==prompt,"prompt digest")
    body=free21.patch(blob(HERE/"tw_observe.py"),s.PINS["tw_observe.py"],[
        ("        out = old(self,logits,spec_decode_metadata)\n",AROUND),
        ("        results = None\n","        results = None\n        witness26 = None\n"),
        ("            try:\n                results = describe(",
         "            if selected26 is not None:\n"
         "                witness26=selected26.finish(tokens)\n"
         "            try:\n                results = describe("),
        ("rows=rows,results=results)","rows=rows,results=results,witness26=witness26)")])
    hook=blob(HERE/"mask21_probe.py").split(b"class _Scores21:",1)[0]
    body+=b"\n"+hook+blob(HERE/"witness26_probe.py")
    body+=f"\n_PROMPT26={prompt!r}\n_STEPS26={STEPS!r}\n".encode()
    compile(body,"<tw_observe.witness26>","exec")
    return body


def controls(a):
    for name,pin in {**SOURCES,**REPORTS}.items():
        check(sha(blob(HERE/name))==pin,"source or control drift "+name)
    b,r,p=[json.loads(blob(HERE/name)) for name in REPORTS]
    n.original(b)
    check(b["Aobs"]==p["Aobs"]==r["A1"]==json.loads(json.dumps(a["summary"])) and
          r["B"]==b["Bobs"] and r["A2"]["owner"]==OWNERS["A2"] and
          r["A1_A2"]["exact"] and r["witness"]["matched_context"] and
          r["finding"]=="native_repeat_agrees_with_A1_at_487" and
          p["Bobs"]["owner"]==OWNERS["P"] and p["replay_exact"] and all(p["gates"].values()),
          "A1/A2/P/B historical relation")
    return p,b


def setup(arm,helpers,workspace):
    check(arm in ("P","B"),"arm")
    root=helpers.parent
    if arm=="B":
        ctx,a=old.setup(helpers)
        old.bind_prior(ctx,root)
    else:
        ctx,a,x,receipt=s.open_native(helpers,s.Q32,None)
        s.configure(ctx,a,x,receipt,root/"tw22stack64")
        s.bind_prior(ctx,root)
    p,b=controls(a)
    check(ctx.prior["verification_only"] and base.q64.sha_env(ctx.env)==ctx.env_sha,
          "verification or environment")
    for d in (p,b):
        for k in ("window","order_sha256","layout","source","source_plan"):
            check(ctx.binding[k]==d["binding"][k],"historical order "+k)
    check(ctx.binding["stack"]==(p if arm=="P" else b)["binding"]["stack"],"stack")
    model,=[Path(v) for v in ctx.original if isinstance(v,str) and v.endswith("/model")]
    for name,pin in score21.PINS.items():
        check(digest((model if name=="generation_config.json" else workspace)/name)==pin,name)
    ids=json.loads((model/"generation_config.json").read_bytes())["eos_token_id"]
    ctx.stops=sorted(OBS.token_hash([i]) for i in ids)
    ctx.prompt=OBS.token_hash(ctx.prompts[FC.KEYS.index(KEY)])
    check(ctx.prompt in ctx.keys[2:],"selected prompt")
    observer=render(ctx.prompt)
    original=ctx.mp.stage.__globals__["HERE"]

    class Site:
        def __truediv__(self,key):
            if key=="tw_observe.py":
                return NS(read_bytes=lambda:observer)
            return original/key

    ctx.mp=NS(stage=private(ctx.mp.stage,HERE=Site()))
    ctx.rendered=dict(ctx.rendered,**{"tw_observe.py":sha(observer)})
    ctx.arm=arm
    ctx.binding=dict(ctx.binding,arm=arm,prompt=ctx.prompt,steps=list(STEPS),reports=REPORTS,
                     witnesses=SOURCES,policy=score21.PINS)
    return ctx,a


def expected(ctx,root,role,port):
    render_plan=old.expected if ctx.arm=="B" else s.expected
    doc,files=private(render_plan,__file__=__file__)(ctx,root,role,port)
    check(role=="Bobs" and doc["plugin_hashes"]==ctx.rendered and
          doc["plugin_env"]["Q38_WEAVE_MODE"]=="measure","plugin drift")
    return doc,files


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("arm",choices=("P","B"))
    for name in ("helpers","workspace","owner","parent-owner"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True),
                         required=name in ("helpers","workspace"))
    opt=cli.parse_args()
    check(bool(opt.owner)==(opt.action=="audit") and
          (not opt.parent_owner or opt.owner and opt.arm=="B"),"owner arguments")
    ctx,a=setup(opt.arm,opt.helpers,opt.workspace)
    if opt.action=="run":
        private(base.run,expected=expected)(ctx,"Bobs")
        return
    if opt.action=="plan":
        plan,_=expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        result=dict(arm=ctx.arm,plan_only=True,formal=False,binding=ctx.binding,prior=ctx.prior,
                    plugins=plan["plugin_hashes"],env=plan["plugin_env"],launcher=plan["launcher_sha"])
    else:
        from witness26_audit import audit
        result=audit(opt,ctx,a)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if opt.action=="audit" and not result["replay_exact"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()

"""S115. Process-local deterministic algorithm request against default S31 FIA.

A change in torch's control state does not establish what a device kernel used.
Use only the original six-head FIA with the unmodified page, row and mask ABI.
"""
from pathlib import Path
from hashlib import sha256
import inspect
import argparse
import os
import json

import fia112 as p
from fia112 import s, require, bind, specialize, incorrect

PINS=dict(p.PINS,**{"fia112.py":"50d4323a268875cad4812c87f2903ed02772ca627bdddfb24e62674b9faa91f0"})
PLAN=dict(p.PLAN,policy="S115",limited=None,torch_deterministic=True)


def source():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def verify():
    require(p.source()==PINS["fia112.py"],"S112 source")
    p.verify()


def state(api,main,side):
    import torch as t
    return [t.are_deterministic_algorithms_enabled(),t.is_deterministic_algorithms_warn_only_enabled(),
            s.limits(api,main,side)]


def proof(x,arm):
    require(type(arm) is int and arm in (0,1),"arm")
    base=[False,False,[[20,40],[20,40]]]
    now=[bool(arm),False,base[2]]
    require(x==[base,now,now,base] and all(type(z[0]) is bool and type(z[1]) is bool for z in x),
            "deterministic control drift")


def summarize(blocks,scores,reference):
    result=bind(p.summarize,proof=proof)(blocks,scores,reference)
    result["requested"]=result.pop("limited")
    result["device_mode_verified"]=False
    result["contrast"]=bool(result["candidate_screen_exact"] and result["native_drift"])
    return result


def audit(data):
    require(data["torch_npu"]=="2.10.0.post7","runtime")
    return bind(s.audit,verify=verify,PINS=PINS,PLAN=PLAN,source=source,summarize=summarize)(data)


def build():
    verify()
    text=inspect.getsource(s.block)
    for a,b in (("api.set_stream_limit(side,vector_num=VECTOR)","t.use_deterministic_algorithms(True)"),
                ("api.reset_stream_limit(side)","t.use_deterministic_algorithms(False)")):
        require(text.count(a)==1,"S75 block anchor")
        text=text.replace(a,b)
    ns=dict(s.block.__globals__,proof=proof,limits=state)
    exec(compile(text,"<S115/block>","exec"),ns)
    line="blocks.append([block(t,op,kw,live,scores,main,side,a) for a in order(i)])"
    return specialize(s.run,line,line+"\n            if incorrect(blocks[-1], scores):\n                break",
                      block=ns["block"],incorrect=incorrect,verify=verify,source=source,PINS=PINS,
                      PLAN=PLAN,summarize=summarize,audit=audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pin", "run", "audit"))
    parser.add_argument("rank", type=int, choices=range(4))
    parser.add_argument("path", nargs="?", type=Path)
    args = parser.parse_args()
    run = build()
    rank = args.rank
    if args.mode == "pin":
        require(args.path is None, "pin arguments")
        print(s.CAPTURE[rank])
        return 0
    path = args.path
    require(path is not None and path.resolve(strict=True) == path, "absolute argument")
    if args.mode == "audit":
        data = json.loads(path.read_bytes())
        require(data["rank"] == rank and path.name == "fia115.json", "receipt or rank")
        print(json.dumps(audit(data), sort_keys=True, allow_nan=False))
        return 0
    owner = Path(os.environ["QWEN_RUN_EVIDENCE"])
    require(owner.resolve(strict=True) == owner and owner.name.startswith("tw115-")
            and f".physical-{rank+2}." in owner.name and os.environ["ASCEND_RT_VISIBLE_DEVICES"] == str(rank)
            and path == owner.parent/s.OWNER/"Aobs"/f"private31-r{rank}", "MAIN binding")
    data = run(rank, path, s.CAPTURE[rank])
    with (owner/"fia115.json").open("x", encoding="utf-8") as f:
        print(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)
    print(json.dumps(data["summary"], sort_keys=True, allow_nan=False))
    return 0 if data["summary"]["exact"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

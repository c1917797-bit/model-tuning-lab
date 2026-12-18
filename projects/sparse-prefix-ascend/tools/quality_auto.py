"""Replay actual 0.2.0.dev1 prefix selection, assuming serial arrivals and instant commits.

Only checkpoint coverage is estimated. No worker, HTTP request or kernel is run.
"""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj

from quality_online import load

path=Path(__file__).resolve().parents[2]/"hypic-paper-ascend-20261209/monkeypatch/hypic-prefix/hypic_prefix/scheduler.py"
spec=importlib.util.spec_from_file_location("hypic_auto",path)
impl=importlib.util.module_from_spec(spec)
spec.loader.exec_module(impl)


def simulate(cases):
    with TemporaryDirectory() as name:
        session=impl._Session(Path(name))
        modes=Counter()
        reused=0
        for i,(ids,_) in enumerate(cases,1):
            item=session.choose(Obj(prompt_token_ids=ids),40960,{},set(session.entries))
            if item is None:
                raise RuntimeError("no slot under serial assumptions")
            n=item["tokens"]
            hot=item["mode"]=="hot"
            reused+=int(hot)*n
            modes.update([item["mode"]])
            row=Obj(req_id=str(i),num_computed_tokens=n if hot else 0,block_ids=())
            request=Obj(prefill_stats=None)
            out=Obj(scheduled_new_reqs=[row],num_scheduled_tokens={str(i):len(ids)-n if hot else n})
            # Replace ticket I/O only. Admission and digest history use the actual code.
            from unittest.mock import patch, mock_open
            with patch.object(Path,"open",mock_open()):
                session.record(Obj(requests={str(i):request},current_step=i),out,{str(i):item})
    return dict(n=len(cases),total=sum(len(ids) for ids,_ in cases),modes=modes,reused=reused)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("tokenizer",type=Path)
    args=p.parse_args()
    cases=list(load(args.archive,args.tokenizer))
    shuffled=cases.copy()
    random.Random(20261218).shuffle(shuffled)
    print(json.dumps(dict(source=simulate(cases),shuffled=simulate(shuffled))))

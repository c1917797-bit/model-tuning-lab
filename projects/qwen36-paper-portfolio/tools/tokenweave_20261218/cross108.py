"""S108. Replay S101 and extend its equality partitions to the S102 observer.

Only sealed artifacts from this evidence host are admitted. No reference
replacement, majority decision, timing or graph-internal claims.
"""
from contextlib import redirect_stdout
from hashlib import sha256
import inspect
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import cross101 as previous
from cross101 import old, read, need


def specialize(fn, pairs, **overrides):
    code=inspect.getsource(fn)
    for left,right in pairs:
        need(code.count(left)==1)
        code=code.replace(left,right)
    ns=dict(fn.__globals__,**overrides)
    exec(compile(code,"<S108>","exec"),ns)
    return ns[fn.__name__]


def review(d):
    captured=[]
    def record(t,arms):
        captured.append((t,list(arms)))
        return previous.compare(t,arms)
    body=read(d/"tw101-seven.7nYaQjDM"/"report.json")
    need(sha256(body).hexdigest()=="104b029bd75f38fc32dc776d41b27b320cfc85fa0f725f0f274d86c6cffb3993")
    need(old.encoded(specialize(previous.review,[],compare=record)(d,True))==body)
    (t,arms),=captured
    current=specialize(previous.candidate,[('"heads100","state100"', '"slots102","state102"'),
                                           ('import state100 as h','import state102 as h')])
    entry="tw102-slots.FzUJj7zY"
    need(sha256(read(d/entry/"audit.json")).hexdigest()==
         "ce2ff48a44367742210b842944d2520b6c73d902dba42e79487a058d7adc7162")
    arms.append(current(d,t,entry,"07d730657fbe8fd955bf69653416b401b18fbee416ef4114967855dd24496cf5",True))
    compare=specialize(previous.compare,[('(["H100"] if len(arms)==7 else [])','["H100","B102"]')])
    result=compare(t,arms)
    old.seals(d)
    need(result["items_per_pair"]==434688 and result["steps"]==849
         and result["compared_to"]=="B102")
    return result


if __name__=="__main__":
    need(len(sys.argv)==2)
    with tempfile.TemporaryDirectory(prefix="tw108-") as tmp:
        root=Path(tmp).resolve(strict=True)
        tempfile.tempdir=str(root)
        sys.addaudithook(lambda event,args:old.read_only(event,args,root))
        with redirect_stdout(StringIO()):
            data=review(Path(sys.argv[1]).resolve(strict=True))
        print(old.encoded(data).decode(),end="")

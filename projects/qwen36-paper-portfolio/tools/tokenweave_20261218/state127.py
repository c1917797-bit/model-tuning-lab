"""S127. Actual v2 LSE target route, S64 row observer and unchanged S126 mixed windows."""
import sys
import state97 as p
from state97 import HOME, digest, check, specialize, private
import observe97, route127, row64
from types import SimpleNamespace


def render(blob):
    # Reuse the two sealed observer edits on the same S60 probe. Neither
    # row hashing nor live FIA dispatch replaces the actual model forward.
    head,tail=blob.split(observe97.ANCHOR)
    original=route127.render(blob)
    check(original.startswith(head) and original.count(tail)==1,"S127 dispatch patch")
    call,other=original[len(head):].split(tail)
    annotated=row64.render(blob)
    check(annotated.count(observe97.ANCHOR)==1 and call.strip(),"S127 row patch")
    out=annotated.replace(observe97.ANCHOR,call)+other
    compile(out,"<S127>","exec")
    return out


def read(root):
    data=route127.read(root)
    paths=[root/"q38_row64"/("rank-%d.jsonl"%i) for i in range(4)]
    check(all(f.resolve(strict=True)==f for f in paths),"row binding")
    data["row127"]=[digest(f) for f in paths]
    return data


active=SimpleNamespace(render=render,read=read)


def plan(helpers):
    for name,pin in (
            ("state97.py","645aeaab02a7ac1c66a23983d2aef3458088afe7d58d416d0fcc3b449d761558"),
            ("observe97.py","2d8c58bd87978aef8191b4a5571ff43c2f4e6cb8db4d9d88e81bbf866d2caad3")):
        check(digest(HOME/name)==pin,"S97 source")
    build=specialize(p.plan,'("observe97.py","state97.py","tap69.py")',
                     '("observe97.py","state97.py","tap69.py","attach126.py","state127.py","route127.py","row64.py","hhk123.py","shadow126.py","chain109.py","fia110.py","cycle32.py","overlap29.py","read109.py")',
                     observe97=active)
    ctx,doc,a,left=build(helpers)
    doc.update(stage="S127",candidate="S38 THK-HHK windows with ragged v2 LSE for actual target outputs and post-state rows",
               base="S97 diagnostic harness",formal=False)
    return ctx,doc,a,left


def audit(ctx,doc,a,left,owner):
    base=specialize(p.base_audit,"tw97-shadow","tw127-ragged")
    data=private(p.audit,observe97=active,base_audit=base)(ctx,doc,a,left,owner)
    data.update(data.pop("timing97"))
    return data


if __name__=="__main__":
    sys.exit(specialize(p.main,"tw97-shadow","tw127-ragged",plan=plan,audit=audit)())

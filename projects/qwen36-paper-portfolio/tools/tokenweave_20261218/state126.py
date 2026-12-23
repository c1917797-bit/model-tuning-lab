"""Run one layout candidate with a state observer in the S97 diagnostic entry. No timing credit."""
import sys
import state97 as p
from state97 import HOME, digest, check, specialize, private
import attach126


def plan(helpers):
    for name,pin in (
            ("state97.py","645aeaab02a7ac1c66a23983d2aef3458088afe7d58d416d0fcc3b449d761558"),
            ("observe97.py","2d8c58bd87978aef8191b4a5571ff43c2f4e6cb8db4d9d88e81bbf866d2caad3")):
        check(digest(HOME/name)==pin,"S97 source")
    build=specialize(p.plan,'("observe97.py","state97.py","tap69.py")',
                     '("observe97.py","state97.py","tap69.py","attach126.py","state126.py","hhk123.py","shadow126.py","chain109.py","fia110.py","cycle32.py","overlap29.py","read109.py")',
                     observe97=attach126)
    ctx,doc,a,left=build(helpers)
    doc.update(stage="S126",candidate="S38 intra-forward THK-HHK timing plus post-forward v2 LSE diagnostic",
               base="S97 diagnostic harness",formal=False)
    return ctx,doc,a,left


def audit(ctx,doc,a,left,owner):
    base=specialize(p.base_audit,"tw97-shadow","tw126-cycle")
    data=private(p.audit,observe97=attach126,base_audit=base)(ctx,doc,a,left,owner)
    data.update(data.pop("timing97"))
    return data


if __name__=="__main__":
    sys.exit(specialize(p.main,"tw97-shadow","tw126-cycle",plan=plan,audit=audit)())

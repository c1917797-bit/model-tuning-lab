"""Run one original candidate with an isolated state observer in the S97 diagnostic entry. No timing credit."""
import sys
import state97 as p
from state97 import HOME, digest, check, specialize, private
import slots102


def plan(helpers):
    for name,pin in (
            ("state97.py","645aeaab02a7ac1c66a23983d2aef3458088afe7d58d416d0fcc3b449d761558"),
            ("observe97.py","2d8c58bd87978aef8191b4a5571ff43c2f4e6cb8db4d9d88e81bbf866d2caad3")):
        check(digest(HOME/name)==pin,"S97 source")
    build=specialize(p.plan,'("observe97.py","state97.py","tap69.py")',
                     '("observe97.py","state97.py","tap69.py","slots102.py","state102.py")',
                     observe97=slots102)
    ctx,doc,a,left=build(helpers)
    doc.update(stage="S102",candidate="observe mixed speculative SSM state and inputs, no substitution",
               base="S97 diagnostic harness",formal=False)
    return ctx,doc,a,left


def audit(ctx,doc,a,left,owner):
    base=specialize(p.base_audit,"tw97-shadow","tw102-slots")
    data=private(p.audit,observe97=slots102,base_audit=base)(ctx,doc,a,left,owner)
    data["slots102"]=data.pop("timing97")
    return data


if __name__=="__main__":
    sys.exit(specialize(p.main,"tw97-shadow","tw102-slots",plan=plan,audit=audit)())

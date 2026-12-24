"""Use the same qualified worker for both arms and both deployments; never execute outside the timed capsule."""
from pathlib import Path
import sys,json
HOME=Path(__file__).resolve().parent
HE=HOME.parent/"tw158-he.brOsyfYa"
sys.path.insert(0,str(HE))
import he158 as h
import queue142 as q
FIXTURE="a8efe443b6d7cfc32642bbc95b7dece216cf9b749f0890ba5c2eb538fe1d6ff4"

def grade(i,arm,owner):
    q.verify(HE,"dab45c39c9716c79a1b8bfb74f2647ce98a9301a0dc88476d08b9231c237e7e3")
    h.need(i in (11,12) and arm in "AB" and owner.parent==q.R and q.read(owner/"exit_code")==0,"scope")
    with h.protected(FIXTURE):
        if q.HERE==h.Y:
            return q.grade.collect(q.D,q.HERE/f"part-{i:03d}",i,arm,owner)
        h.need(q.HERE==h.W,"queue")
        import full151
        return full151.main("score",i,arm,owner)

if __name__=="__main__":
    i,arm,owner=sys.argv[1:]
    print(json.dumps(grade(int(i),arm,Path(owner)),sort_keys=True,allow_nan=False))

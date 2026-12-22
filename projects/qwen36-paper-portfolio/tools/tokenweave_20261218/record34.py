"""Read the sealed A, R and C services on yyp. Never export the device plan."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BOUNDARY = "f90650840061dbcdc5925205d9bfa542469233b3eba5e22aed782807effb9e47"


def digest(data):
    return sha256(data).hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def payload(f):
    check(not f.is_symlink() and f.is_file(), "not a regular input")
    raw = f.read_bytes()
    ids = json.loads(raw)["prompt"]
    check(len(ids) == 65536 and all(type(i) is int and i>=0 for i in ids), "prompt")
    return digest(raw), ids


def freeze(d):
    import boundary32 as b
    from boundary32 import w, z, n, p, PINS
    check(Path(b.__file__).resolve()==HERE/"boundary32.py" and
          z.digest(HERE/"boundary32.py")==BOUNDARY, "observer drift")
    root, here = d.parent, d/"tw19wd"
    check(HERE == z.HERE == here, "site")
    check(all(z.digest(here/f) == h for f, h in PINS.items()), "pins")
    def owner(side):
        found = list(root.glob("tw27-"+side+"64.*"))
        check(len(found) == 1, "unique original owner")
        return found[0]
    ctx, receipts = z.setup(d/"pressure02", d/"natural-q64.QArrOr70/private/frozen.json",
                            "e1062a0b4622f2c11cd988fa8cabb896856dda9516f854d35be4551eb48bf42e")
    A = z.inspect(ctx, owner("a"), "Aobs", receipts)
    native, C = n.prepare(ctx, owner("c"), receipts)
    R = n.inspect(native, owner("r"))
    for arm in (A, C, R):
        w.g.geometry(arm)
    arms = dict(A=A[0], C=C[0], R=R[0])
    report = w.compare(arms, n.compare(native, C, R))
    check(report == json.loads((here/"tw27-witness.json").read_bytes()) and report["replay_exact"],
          "witness replay")
    rows = []
    for key in w.KEYS:
        # Keep the pristine request, never read an emitted token as an input.
        row = {s:arms[s][2][key,0] for s in "ARC"}
        a, r, c = [row[k] for k in "ARC"]
        expected = p.contrast(a,r)
        check(expected["same_input"] and expected["same_local"] and
              p.contrast(c,r)["first_observed"]=="equal", "before-value mismatch")
        fs = [owner(k)/role/"client"/key/"request.json"
              for k,role in (("a","Aobs"),("r","Aobs"),("c","Bobs"))]
        pins = [payload(f) for f in fs]
        check(pins[0][1]==pins[1][1]==pins[2][1], "different prompt")
        check(all(x["loc"]["start"]==0 and 0<=x["loc"]["local"]<x["loc"]["length"]
                  and x["loc"]["row"]+x["loc"]["q"]<=x["loc"]["total"]
                  for x in row.values()), "unobserved first block")
        check(not a["loc"]["split"] and not r["loc"]["split"] and
              a["loc"]["local"]==a["loc"]["row"], "expected native")
        rows.append(dict(key=key,path=str(fs[0]),sha=pins[0][0],observations=row))
    check(len(rows)==len(set(x["key"] for x in rows))==32 and
          sum(x["observations"]["A"]["reduced"]!=x["observations"]["R"]["reduced"]
              for x in rows)==27, "historical coverage")
    return dict(boundary=BOUNDARY, sources=PINS,rows=rows)


if __name__=="__main__":
    print(json.dumps(freeze(Path(sys.argv[1]).resolve()),sort_keys=True,allow_nan=False))

"""S130. Bind an original-release Q32 diagnostic, changing only tw_live.py."""
import argparse
import json
from pathlib import Path
import port58 as p
from port58 import digest, need, read
import ragged130 as r


PORT = "96498642dbccf76e1ccdfc76645e0857c42d06dcb0b07d846d47421e40cab343"


def bound(parent):
    home = Path(__file__).resolve().parent
    need(Path(p.__file__).resolve() == home/"port58.py" and
         Path(r.__file__).resolve() == home/"ragged130.py", "local modules")
    lib = p.module(home/"port58.py", read(home/"port58.py", PORT))
    data = p.render(parent)
    old = data["tw_live.py"]
    doc = json.loads(data[p.MANIFEST])
    need(digest(old) == p.LIVE and digest(data[p.MANIFEST]) ==
         "57654bb2a806f8b9f81b32fd7475ce170c46e67119eec593ca6a7a6ab146d1f3", "S58")
    new = r.render(old, receipt=True)
    lib.LIVE = digest(new)
    lib.SITE = dict(p.SITE, **{"tw_live.py": lib.LIVE})
    need(lib.LIVE != p.LIVE and lib.embedded(new) == p.embedded(old), "resident code")
    doc["files"]["tw_live.py"] = lib.LIVE
    doc.update(parent_live130=p.LIVE, generator130=digest(read(Path(r.__file__))),
               scope="S130 Q32 original release, numerical diagnostic, no performance credit")
    data[p.MANIFEST] = (json.dumps(doc, sort_keys=True, indent=2)+"\n").encode()
    data["tw_live.py"] = new
    def render(folder):
        need(folder == parent, "unexpected parent")
        return data.copy()
    lib.render = render
    return lib


def calls(root, pids, pin):
    def group(stem):
        paths = [root/(stem+"-r%d.json"%i) for i in range(4)]
        found = [i for i,f in enumerate(paths) if f.exists()]
        batches = []
        for i in found:
            d = json.loads(read(paths[i]))
            b = d["batches"]
            need(d["rank"] == i and d["pid"] == pids[i] and d["sha256"] == pin and
                 d["steps"] == len(b) > 0 and d["calls"] == sum(x[2] for x in b)
                 and all(2 <= n <= 32 and m == n*2-1 and 0 <= t <= 16 for n,m,t in b),
                 "unbound receipt")
            batches.append(b)
        need(not batches or all(b == batches[0] for b in batches), "rank disagreement")
        return dict(ranks=found, batches=batches[0] if batches else [],
                    calls=sum(x[2] for b in batches for x in b))
    first = group("ragged130-first")
    final = group("ragged130")
    if first["ranks"]:
        need(first["batches"][-1][2] == 16, "first full dispatch")
    if final["ranks"]:
        need(final["batches"][:len(first["batches"])] == first["batches"], "prefix")
    return dict(first=first, final=final,
                witnessed=len(first["ranks"]) == 4,
                complete=len(final["ranks"]) == 4 and len(first["ranks"]) == 4 and
                         all(x[2] == 16 for x in final["batches"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build","check","coverage"))
    parser.add_argument("parent", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--reports", nargs=3, type=Path)
    a = parser.parse_args()
    need(bool(a.reports) == (a.action == "coverage"), "arguments")
    lib = bound(a.parent)
    if a.reports:
        doc = lib.coverage(a.parent, a.target, *a.reports)
        need(doc["mode"] == "verify", "numerical run only")
        doc.update(route130=calls(a.reports[0]/"candidate",doc["pids"],lib.LIVE))
    else:
        d = lib.deploy(a.parent,a.target,a.action == "build")
        doc = dict(manifest_sha256=d["manifest_sha256"], site=lib.SITE,
                   parent_live=p.LIVE, original_http=True)
    doc.update(formal=False, performance_credit=False, numerical_gate_passed=False)
    print(json.dumps(doc, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

"""Recheck both completed S338 installs with the pinned 0.2.0 buffer metadata.

Run on yyp as python3.11 -B - < .../audit342.py in the S338 directory.
No file within the original run is changed, and no server is called.
"""
import json
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import control338 as c

PIN = "b883fd14de6934a870cfa413d6519cfaf20c7e5024b1cebdcce6fe313da5353e"
SRC = "50432e321d135e5a5e8c56c7e238b1da1be5b012ce1997f559542c9cd118097d"
PROOF = "2e67881b1bcfed27200ffa2027cc02f9a5dcf841853f4cb10c926c7cd8dbdea6"
CONTROL = "663b59c3be33469573130c61b49d971823d7e98932df075cc4af275af66e62db"
FAILED = "97232699c0ea3a4d4fc13b47c86cdac88bfd9727cd0708acb98ceb00de88cdcb"
TREE = {32:"1dcc63a043cb5b21c146ce622f64faf91f11f78a16a20efadfde3f7490b84b1d",
        64:"d70229f8185b8fbca7b336a07a885c94554e6ef2c8eb4deae9e803d1a484b055"}


def audit():
    c.guard(PIN)
    cwd = Path.cwd()
    original = cwd/"proof338.py"
    source = c.SITE/"q38_weave/tw_live.py"
    c.check(c.digest(original) == PROOF and c.digest(cwd/"control338.py") == CONTROL and
            c.digest(cwd/"failure64.json") == FAILED and c.digest(source) == SRC and
            "buffers=(6 if verify else 6)" in source.read_text() and
            "ValueError: projection identity or missing hit" in (cwd/"queue64.log").read_text(),
            "recorded failure or source drift")
    code = original.read_text()
    old = 'meta["buffers"] == (12 if k == 64 and mode == "measure" else 6)'
    c.check(code.count(old) == 1, "unique version-dependent field")
    proof = ModuleType("proof342")
    exec(compile(code.replace(old, 'meta["buffers"] == 6'), str(original), "exec"), proof.__dict__)
    records = {}
    with patch.object(c, "proof338", proof):
        for k in (32, 64):
            result = c.audit(PIN, k)
            owner = c.q.owner(c.label(k))
            c.check(c.read(cwd/f"identity{k}.json") == c.read(c.q.E/f"tw338-{k}-claim.json") and
                    result["tree"] == TREE[k] and result["proof"]["loaded_sha256"]["tw_live"] == SRC
                    and result["wheel"] == c.WHEEL, "owner, tree or payload")
            if k == 32:
                c.check(json.loads(json.dumps(result)) == c.read(cwd/"result32.json"), "unchanged profile")
            t, _ = c.context(k)
            stats, _ = c.score.readback(t, owner/"candidate", "user-install")
            c.check(stats["metrics"] == result["metrics"], "clock")
            p = result["proof"]
            records[k] = dict(profile=k, owner=owner.name, tree=result["tree"], client=result["client"],
                              entry=result["entry"], match=result["vs_a"]["matched"], pool=result["pool"],
                              ranks=[[i["physical"], i["direct_calls"]] for i in p["ranks"]],
                              projection_rows=p["projection_rows"], pids=p["pids"], resident=p["resident"],
                              direct_calls=p["direct_calls"], mixed_events=p["mixed_events"],
                              release_modules_sha256=p["release_modules_sha256"], metrics=stats["metrics"],
                              apc_hits=stats["apc_hit_tokens"], pressure=stats["pressure"])
    return dict(job=cwd.name, pin=PIN, wheel=c.WHEEL, buffers=6, profiles=records,
                install_check=True, formal=False, original_failure=FAILED)


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))

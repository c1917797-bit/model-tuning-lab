"""Private request-22 geometry and historical projection controls. On yyp only.

From the sealed tw19wd directory, include the source folder on PYTHONPATH.
With umask 077 and noclobber, redirect stdout into a new private plan file.
No prompt IDs, output tokens or model values are serialized. Keep all request
paths, identities and per-rank reference hashes on the machine of origin.
"""
import json
from pathlib import Path
import sys

if __name__=="__main__":
    sys.path.insert(0,str(Path(sys.argv[1]).resolve()/"tw19wd"))

import prefix36 as pref
import record34
from record34 import check

SOURCES = {"prefix36.py":"fd444f65a44158802710de77902d96790cc6fd1d586cfb2d579d767003c67416",
           "record34.py":"2ee077a069d2586ee656181cd11db866e8e5ae2388c3e032d813602576648ce0"}


def positions(blocks):
    """Expand the geometry-only K64 hypothesis, independent of any replay output."""
    left,right = blocks["A"],blocks["B"]
    check(len(left)==len(right)==11 and [r["q"] for r in left]==[7168]*9+[896,128],
          "sealed 64K block lengths")
    result = []
    end = 0
    for a,b in zip(left,right):
        check(a["start"]==b["start"]==end and a["q"]==b["q"]>0,
              "unequal chunk boundaries")
        check(all(x["geometry_source"] in ("target","other_request") for x in (a,b)),
              "unobserved height")
        end+=a["q"]
        for pos in range(a["start"],end):
            if pref.p.signature(pref.point(a,pos)) != pref.p.signature(pref.point(b,pos)):
                result.append(pos)
    check(end==65536,"incomplete prefill")
    return result


def pack(summary,arms,files):
    key = pref.KEY
    seen = summary["observed"]
    blocks = seen["blocks"]
    hypothesis = summary["inferred_k64"]
    places = positions(blocks)
    check(key==summary["request"]=="request-22" and summary["layer"]==0 and
          summary["prompt_length"]==65536 and seen["equal_probe_rows"]==12 and
          seen["first_output_change"]==80 and seen["first_draft_change"]==81 and
          not seen["same_first_hidden"] and not seen["same_first_logits"],"target scope")
    check(len(places)==hypothesis["counts"]["different_signature"]==32
          and places[0]==hypothesis["first"]["different_signature"]==14915,
          "signature coverage")
    check(set(arms)==set(files)=={"A","B"} and files["A"]!=files["B"],"independent requests")
    paths,hashes,obs = {},{},{}
    for side,item in arms.items():
        path = files[side]
        pin,ids = record34.payload(path)
        initial = item[1]["records"][key]
        check(initial["request"]==pin and initial["prompt"]==pref.z.OBS.token_hash(ids),
              "request or prompt drift")
        paths[side],hashes[side] = str(path),pin
        obs[side] = {str(pos):item[2][key,pos] for pos in pref.ANCHORS}
    check(hashes["A"]==hashes["B"],"different payloads")
    for pos in pref.ANCHORS:
        a,b = (obs[side][str(pos)] for side in ("A","B"))
        check(all(set(v)=={"inputs","local_sums","reduced","loc"}
                  and len(v["inputs"])==len(v["local_sums"])==4 for v in (a,b))
              and pref.p.contrast(a,b)["first_observed"]=="equal","reference mismatch")
    return dict(key=key,path=paths["A"],sha=hashes["A"],paths=paths,hashes=hashes,
                blocks=blocks,observations=obs,positions=places,anchors=list(pref.ANCHORS),
                sources=SOURCES,history=pref.PINS,formal=False,numerical_approval=False)


def freeze(d):
    import recover35
    for module in (pref,record34):
        src = Path(module.__file__).resolve()
        name = module.__name__+".py"
        check(src.name==name and record34.digest(src.read_bytes())==SOURCES[name],
              "input reader changed")
    owners = dict(A=pref.c.CTRL,B=recover35.OWNER)
    files = {k:d.parent/name/(k+"obs")/"client"/pref.KEY/"request.json"
             for k,name in owners.items()}
    captured = {}
    def retain(a,b):
        check(not captured,"repeated inspection")
        summary = pref.summarize(a,b)
        captured.update(A=a,B=b)
        return summary
    # Reuse the complete, hash-bound two-service audit exactly once. Retain the
    # already inspected rank records in a private closure, never patch globals.
    summary = pref.c.private(pref.audit,summarize=retain)(d)
    return pack(summary,captured,files)


if __name__=="__main__":
    check(not sys.stdout.isatty(),"redirect into a new private file on yyp")
    print(json.dumps(freeze(Path(sys.argv[1]).resolve()),sort_keys=True,allow_nan=False))

"""Reconcile the sealed, single-card request-23 gate/cut experiment.

python3 -B check_cross40.py "$D"
Reads scheduler and native evidence only. No torch, device, model or raw output.
The six summaries permit consistency checks, not independent tensor recomputation.
"""
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys

import cross40 as cross
import verify40
from local40 import require


TAG = "tw40-cross0"
BOOT = "c8932133-701b-41a3-85ff-80c7036e788c"
OWNER = "tw40-cross0.physical-2.WborYCAT"
ADMISSION = "single-tw40-cross0.0xbr0gut"
MANIFEST = "2f601704d053e93da55bc930458f5dcaa5c3fe2ffe02ec52da5c780628ccdb60"
RESULT = "2d6d8b7562f27b8251b75b05e258c76bc81e54d74f536e444024df4ecd102c4b"
ENTRY = "8c8b3fc54da8a0ae38b5111b6fbedd5ac2da3e73d24ae135e9fdae2143226d8d"
SOURCE = "bef3d287dfa12f441d010a1c45cfeb45f8dd256e21d45c5143fad711adc8329d"
ARMS = ("AA","AR","RA","RR")
LENGTH = 65536


def load(raw):
    def unique(items):
        require(len(items)==len(dict(items)), "duplicate receipt field")
        return dict(items)
    return json.loads(raw,object_pairs_hook=unique)


def read(path):
    require(path.is_file() and not path.is_symlink(),"missing or linked "+path.name)
    return path.read_bytes()


def digest(path):
    require(path.is_file() and not path.is_symlink(),"missing or linked "+path.name)
    h = sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(1<<20),b""):
            h.update(buf)
    return h.hexdigest()


def manifest(owner):
    listing = read(owner/"SHA256SUMS")
    require(sha256(listing).hexdigest()==MANIFEST, "changed manifest")
    seen = set()
    for line in listing.decode().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)",line)
        require(match is not None, "malformed SHA256SUMS")
        path = owner/match[2]
        require(".." not in path.parts and owner in path.parents and
                not any(p.is_symlink() for p in path.parents if owner in p.parents)
                and path not in seen and digest(path)==match[1], "manifest entry drift")
        seen.add(path)
    require(owner/"cross.json" in seen, "cross.json missing from SHA256SUMS")


def receipts(root):
    # A refused attempt can exist beside the one that actually ran.
    state = root/".main-state"
    choices = [p for p in state.glob("single-"+TAG+".*") if (p/"admission.json").exists()]
    owners = list(root.glob(TAG+".physical-2.*"))
    require(len(choices)==len(owners)==1 and
            all(p.is_dir() and not p.is_symlink() for p in (state,*choices,*owners)),
            "ambiguous or missing MAIN evidence")
    request,owner = choices[0],owners[0]
    require(request.name==ADMISSION and owner.name==OWNER, "MAIN identity")
    a = load(read(request/"admission.json"))
    e = load(read(request/"native_exit.json"))
    budget = a["budget"]
    start,end,limit = a["at_boottime"],e["target_boottime"],a["latest_planned_end"]
    require(a["boot_id"]==BOOT and a["mode"]=="single" and a["card"]==2
            and type(budget) is int and budget==142
            and all(type(v) in (float,int) and math.isfinite(v) for v in (start,end,limit))
            and 0<=start<=end<=limit and abs(limit-(start+budget+120))<1e-6,
            "MAIN admission or clock")
    require(type(e["status"]) is int and e["status"]==0 and
            read(owner/"exit_code").strip()==b"0" and
            load(read(owner/"physical-mapping.json"))==dict(physical=2,logical=0,visible_count=1),
            "MAIN exit or physical mapping")
    manifest(owner)
    raw = read(owner/"cross.json")
    require(sha256(raw).hexdigest()==RESULT, "changed cross.json")
    doc = load(raw.splitlines()[-1])
    return doc,dict(owner=owner.name,admission=request.name,boot_id=BOOT,budget=budget,
                    manifest=MANIFEST,result=RESULT,entry=ENTRY)


def distance_triple(distances):
    require(2*max(distances)<=sum(distances),"inconsistent Hamming distances")


def relations(pairs,starts,native):
    """Support invariants valid for both equal and unequal trajectories."""
    names = {a+"_"+b for a,b in combinations(ARMS,2)}
    require(set(pairs)==names and len(starts)==2, "six pairs required")
    cuts = {}
    for key,seq in zip("AR",starts):
        require(len(seq)==11 and seq[0]==0 and all(type(x) is int for x in seq)
                and all(3<=y-x<=8064 for x,y in zip(seq,seq[1:]+[LENGTH])), "native cuts")
        cuts[key] = set(seq+[LENGTH])
    states = {}
    for name,p in pairs.items():
        a,b = name.split("_")
        expected = sorted(cuts[a[1]] & cuts[b[1]])
        require(set(p)=={"rows","words","first","states"}, "pair schema")
        n,w,first = p["rows"],p["words"],p["first"]
        require(type(n) is int and type(w) is int and 0<=n<=LENGTH and n<=w<=n*1536
                and (first is None if n==0 else type(first) is int and 0<=first<=LENGTH-n),
                "row, word or first difference")
        s = p["states"]
        require(type(s) is list and all(type(v) is list and len(v)==2 and
                all(type(x) is int for x in v) and 0<=v[1]<=12*128*128 for v in s)
                and [v[0] for v in s]==expected and s[0][1]==0, "common cuts or initial state")
        states[name] = dict(s)
    diag = pairs["AA_RR"]
    require(native["delta"]["fla"]=={k:diag[k] for k in ("rows","first")} and
            native["final_fla_equal"] is (states["AA_RR"][LENGTH]==0),"native diagonal")
    for triple in combinations(ARMS,3):
        edges = [a+"_"+b for a,b in combinations(triple,2)]
        for field in ("rows","words"):
            distance_triple([pairs[k][field] for k in edges])
        firsts = [pairs[k]["first"] for k in edges if pairs[k]["first"] is not None]
        # If X and Y first differ at i, then at i at least one must differ
        # from Z too (or there was already an earlier difference).
        require(not firsts or firsts.count(min(firsts))>=2, "inconsistent first difference")
        for p in set.intersection(*(set(states[k]) for k in edges)):
            distance_triple([states[k][p] for k in edges])
    return {k:dict(rows=p["rows"],words=p["words"],first=p["first"],
                   nonzero_cuts=sum(v!=0 for v in states[k].values()),
                   ends=len(states[k])-1,final_words=states[k][LENGTH])
            for k,p in pairs.items()}


def validate(doc,prior,native):
    require(doc["source"]==SOURCE and doc["native_receipt"]==cross.NATIVE and
            doc["owners"]==dict(zip("AR",cross.base.OWNERS)) and doc["starts"]==prior["starts"]
            and doc["stack"]==prior["stack"] and doc["torch_npu"]==prior["torch_npu"]
            and doc["key"]=="request-23" and doc["prompt"]==LENGTH and
            doc["physical"]==2 and doc["rank"]==doc["layer"]==0 and
            doc["arms"]==list(ARMS) and doc["order"]=="native gates / native FLA cuts"
            and doc["blocks"]==dict.fromkeys(ARMS,11) and
            doc["live_anchor_pairs"]==dict(A=0,R=12), "cross source, geometry or stack")
    require(all(doc[k] is False for k in ("formal","TP4","full_state","performance_claim",
                "numerical_approval","plan_only")) and all(doc[k] is True for k in
                ("diagonal_bitwise_controls","no_collectives","unobserved_height_assumes_no_padding")),
            "invalid control or scope")
    require(dict(doc["native"],matched=12)==native and "matched" not in doc["native"]
            and verify40.evaluate(native)["selected_anchors_passed"] and
            all(native["delta"][k]["rows"]==0 for k in ("norm_in","qkv","z","q","k","v")),
            "native control or upstream drift")
    return relations(doc["pairs"],doc["starts"],native)


def audit(d):
    w = d/"tw40-l0.EJVCpQh7"
    require(not w.is_symlink() and digest(Path(cross.__file__))==SOURCE and
            digest(w/"cross40.py")==SOURCE and digest(w/"cross40_owner.sh")==ENTRY,
            "cross40.py source or launcher")
    doc,receipt = receipts(d.parent)
    old = verify40.audit(d)
    prior = cross.prepare(d)[-1]
    pairs = validate(doc,prior,old["results"]["native"])
    return dict(receipt=receipt,source=SOURCE,native_repeats=old["native_repeats"],
                gate_source_then_cuts=True,pairs=pairs,formal=False,throughput_claim=False,
                numerical_approval=False,raw_recomputed=False)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve(strict=True)),sort_keys=True,allow_nan=False))

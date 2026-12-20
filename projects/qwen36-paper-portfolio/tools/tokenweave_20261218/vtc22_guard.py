"""Generate a fresh offline VTC module from the sealed sv64 evidence only.

  vtc22_guard.py build SV_OWNER SV_LAYOUT_JSON FRESH_DIR
  vtc22_guard.py check SV_OWNER SV_LAYOUT_JSON FRESH_DIR
  vtc22_guard.py counterfactual SV_OWNER SV_LAYOUT_JSON SM_OWNER SM_COVERAGE_JSON

The generated file is not a deployment. Never relabel either historical run.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import stack_layout22 as audit
from vtc22_coverage import LAYERS, blob, require, sha


HERE = Path(__file__).resolve().parent
PARENT = "6a26567806c2e38f15f535ffdf678994b64a988ab3fc19041cc6742a7d20dc43"
SUPPLEMENT = "b26c04378ea21bc96523d709f9f81cf070e8bd4b0ce8e301c1f31f5507ec9628"
OWNERS = {
    "verify": ("tw22-sv64.76g0NFo6","023cc5e7df5aab47741e411c7199aceb5db3203cd8fd91e3d6fe0792358ae4fe"),
    "measure": ("tw22-sm64.0LCqYBLo","849c5844091951df930373ae4bd184b1eec078e32fb30d1cccd50443e655aad6"),
}


def records(owner, report, mode):
    owner, report = Path(owner), Path(report)
    name, pin = OWNERS[mode]
    payload = blob(report)
    require(sha(payload)==pin and owner.name==name, "unrecognized owner or report")
    doc = json.loads(payload)
    proj = doc["projection"]
    verify = mode=="verify"
    require(sha(blob(Path(audit.__file__)))==doc["source_sha256"]==SUPPLEMENT
            and doc["owner"]==proj["owner"]==name and doc["mode"]==proj["mode"]==mode
            and doc["formal"] is False and doc["supplemental_layout_accounting"] is True
            and doc["numerical_credit_for_fallback"] is False
            and proj["pins"]==audit.stack.SITE and proj["pins"]["vtc22.py"]==PARENT
            and proj["true_same_input_check"] is verify and proj["eligible_steps"]>0
            and proj["actual_input_checks"]==proj["boundary_checks"]==
                (proj["eligible_steps"]*4*189 if verify else 0), "unbound verification")
    if not verify:
        require(doc["verification_owner"]==OWNERS["verify"][0], "different prior")
    path = owner/"candidate"/"q38_weave"/"vtc22"
    pids = doc["pids"]
    files = [path/f"vtc22-{r}.jsonl" for r in range(4)]
    require(len(pids)==len(set(pids))==4 and all(type(i) is int and i>0 for i in pids)
            and all(p.is_dir() and not p.is_symlink() for p in (owner,path.parent.parent,path.parent,path))
            and set(path.iterdir())==set(files) and set(doc["sha256"])=={f.name for f in files},
            "rank inventory")
    first = None
    for rank,f in enumerate(files):
        raw = blob(f)
        require(sha(raw)==doc["sha256"][f.name],"rank digest")
        events = audit.check_worker(raw,rank,mode,pids[rank])
        require(first is None or events==first, "rank disagreement")
        first = events
    hits, reasons = Counter(), Counter()
    for r in first:
        reasons.update(r["fallback"])
        if r["hits"]:
            hits[",".join(map(str,r["shape"]))] += len(r["hits"])
    require(len(first)==doc["steps"] and sum(r["hits"]==LAYERS for r in first)==doc["completed_steps"]
            and dict(hits)==doc["shape_layer_counts_per_rank"] and dict(reasons)==doc["fallback_per_rank"]
            and sum(r["readbacks"] for r in first)==doc["readbacks_per_rank"]
            and sum(hits.values())*4==doc["direct_calls"]>0
            and doc["verified_calls"]==(doc["direct_calls"] if verify else 0), "coverage drift")
    return first


def allowed(owner, layout):
    # A union of partial successes across steps cannot prove all 48 layers.
    events = records(owner,layout,"verify")
    proven = {tuple(r["shape"]) for r in events
              if r["hits"]==LAYERS and r["checked"]==48 and not r["fallback"] and not r["failed"]}
    require(proven,"no single complete verification")
    return proven


def render(proven):
    data = blob(HERE/"vtc22b.py").replace(b"\r\n",b"\n")
    require(sha(data)==PARENT and proven, "wrong base or empty shape set")
    anchor = b"        frame[\"shape\"] = shape\n"
    entry = b"def prepare(t, frame, live, receivers, layers):"
    require(data.count(anchor)==data.count(entry)==1, "unexpected prepare")
    config = (f"# sv64 layout sha256 {OWNERS['verify'][1]}\n"
              f"_VTC22_FULL48 = frozenset({sorted(proven)!r})\n\n\n").encode()
    guard = b'''        if tuple(shape) not in _VTC22_FULL48:
            reject[key] = "unverified_shape"
            continue
'''
    result = data.replace(entry,config+entry).replace(anchor,anchor+guard)
    compile(result,"<vtc22_guard>","exec")
    return result


def generate(owner, layout, output, create):
    proven = allowed(owner,layout)
    data = render(proven)
    output = Path(output)
    target = output/"vtc22.py"
    if create:
        output.mkdir(mode=0o700,parents=False,exist_ok=False)
        with target.open("xb") as f:
            f.write(data)
    require(not output.is_symlink() and set(output.iterdir())=={target}
            and blob(target)==data, "generated module drift")
    return dict(offline_only=True,deployed=False,formal=False,source_sha256=PARENT,
                owner=OWNERS["verify"][0],layout_sha256=OWNERS["verify"][1],
                allowed_shapes=sorted(proven),module_sha256=sha(data))


def counterfactual(owner, layout, measured, coverage):
    proven = allowed(owner,layout)
    events = records(measured,coverage,"measure")
    keep = sum(len(r["hits"]) for r in events if r["hits"] and tuple(r["shape"]) in proven)
    return dict(counterfactual_only=True,executed=False,formal=False,
                sv_owner=OWNERS["verify"][0],sm_owner=OWNERS["measure"][0],
                expected_direct_calls=4*keep,expected_native_calls=4*(48*len(events)-keep))


if __name__=="__main__":
    action, *args = sys.argv[1:]
    if action in ("build","check") and len(args)==3:
        result = generate(*args,create=action=="build")
    elif action=="counterfactual" and len(args)==4:
        result = counterfactual(*args)
    else:
        raise SystemExit(__doc__)
    print(json.dumps(result,sort_keys=True,allow_nan=False))

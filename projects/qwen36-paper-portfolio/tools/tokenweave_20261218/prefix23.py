"""Identify the next Q64 positions to instrument, without exporting any token IDs.

In tw19wd after rechecking pb and chunks. Positional indices in prompts are
zero-based. Output event positions are one-based. Only compares through the
first different generated token. No model or NPU access.
"""
import argparse
import json
from pathlib import Path

import prefix22
import probe23 as p
from probe23 import digest, check

HERE=Path(__file__).resolve().parent
PINS={
    "probe23.py":"0e56fd106358106348c2d27ba6daaf2d671ed38dc06d5a339001484b7a32edfd",
    "prefix22.py":"e65673f953a1dcb71774ee30662dbdcf7915f83bbd552a0c1be699eda4a7a733",
    "tw23-chunks.json":"5cff9bc9a83c5a72033c31b3ff3d69d82610fef80a2556190cdd0d5b25424cd8",
    "tw23-pb-audit.json":"502b0b82d94059b7e887d75ba944346900d665dd29d816926a5993369f632a0d",
}


def witnesses(pairs,decode):
    matched={}
    for key,row in pairs["AB"]["requests"].items():
        if not row["same_all_chunks"]:
            continue
        x=row["first_input_difference"]
        positions=row["input_positions_same_through_chunks"]
        check(positions==row["input_positions"]==
              pairs["AR"]["requests"][key]["input_positions_same_through_chunks"] and
              not pairs["BR"]["requests"][key]["input_positions"],"upstream replay disagreement")
        item=dict(positions=positions,same_physical=row["same_all_physical"],
                  first_different_output=row["output_first_diff"])
        if x:
            check(not x["same"]["through_history"] and x["pos"]==positions[0],"input drift")
            item.update(first_changed_ranks=x["input_diff_ranks"],
                        same_current_placement=x["same"]["current_physical"])
        if key in decode:
            w=decode[key]
            check(w["first_difference"]==row["output_first_diff"],"HTTP position")
            if w["same_logits"]:
                item.update(same_first_logits=True,same_first_hidden=w["same_hidden"],
                            first_changed_frame=w["first_context_shape_difference"],
                            event_changes=w["changes"])
        matched[key]=item
    check(len(matched)==7 and sum(len(r["positions"]) for r in matched.values())==16 and
          sum(r.get("same_first_logits",False) for r in matched.values())==3,"control set drift")
    return matched


def audit(helpers,frozen):
    for name,pin in PINS.items():
        check(digest(HERE/name)==pin,"source or evidence drift "+name)
    check(Path(prefix22.__file__).resolve()==HERE/"prefix22.py" and
          Path(p.__file__).resolve()==HERE/"probe23.py","unexpected import")
    prior=p.read(HERE/"tw23-pb-audit.json")
    chunks=p.read(HERE/"tw23-chunks.json")
    check(chunks["free_audit"]==PINS["tw23-pb-audit.json"],"different free pair")
    ctx=p.setup(helpers,frozen)
    a=p.inspect(ctx,ctx.scope/prior["Aobs"]["owner"],"Aobs")
    b=p.inspect(ctx,ctx.scope/prior["Bobs"]["owner"],"Bobs")
    study=p.compare(a,b)
    check(all(prior[k]==json.loads(json.dumps(v,allow_nan=False)) for k,v in study.items()),"pair drift")
    decode=prefix22.extract(a[0],b[0],a[1],b[1],prior)
    return dict(pins=PINS,source=digest(__file__),causal=False,formal=False,
                controls=witnesses(chunks["pairs"],decode))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--helpers",type=Path,required=True)
    cli.add_argument("--frozen",type=Path,required=True)
    args=cli.parse_args()
    print(json.dumps(audit(args.helpers.resolve(strict=True),args.frozen.resolve(strict=True)),
                     sort_keys=True,allow_nan=False))

"""Read-only planning exercise. Never promotes a frame replay to a model timing."""
from hashlib import sha256
import json
from pathlib import Path
import sys

INPUTS="""6ca9e2650dddc57c201795b2707a2151253724bd58ea854f39e10f5eca25533d  tw22stack/tw22-sm32.json
f019306898756921c231fc0ec56963b6fad5c33289589ddbfe14a4466bf314e1  tw22stack/tw22-sm32-audit.json
bcdcdc2f0a2007859379f9407497398edc1a805d457ac8a98ec246ce16cfb959  tw23guard64/tw23-gm.json
96f4dba7811b79aa067a1cbfc213f81999b151794a9c9dec930e3a0e9ebb1a6f  tw23guard64/tw23-gm-projection.json
a2f6e9ca5bc21ca1be87d082e943de23461bde02da2c4d4f496e904a2bcfac48  tw25join.ncf2QqoL/tw26-join-audit.json
2c53025019c373abfcbe2722a09b078ffa0f04b491576fe6cf30cd6cec7fc3ea  tw26piece.0ipX1643/tw26-piece-audit.json"""


def read(root):
    for line in INPUTS.splitlines():
        pin,name=line.split()
        path=root/name
        raw=path.read_bytes()
        if path.is_symlink() or sha256(raw).hexdigest()!=pin:
            raise ValueError("unsealed "+name)
        yield json.loads(raw)


def project(current,steps,per_layer):
    a,b=current["A"]["wall_s"],current["B"]["wall_s"]
    for row in (current["A"],current["B"]):
        if abs(row["wall_s"]*row["output_tok_s"]-32*512)>0.01:
            raise ValueError("workload")
    needed=b-a/1.30
    saved=per_layer*steps*63/1000
    return dict(native_s=a,parent_s=b,eligible_steps=steps,remaining_s=needed,
                required_ms_per_layer=needed*1000/(steps*63),
                hypothetical_saved_s=saved,hypothetical_total_gain_pct=(a/(b-saved)-1)*100,
                hypothetical_remaining_s=needed-saved)


def inspect(root):
    q32,s32,q64,s64,join,piece=read(root)
    groups=[]
    for arm in (join,piece):
        if arm["model_claim"] or arm["holdout_complete"] or arm["exact_chain_checks"]!=3408:
            raise ValueError("wrong evidence")
        pairs=[row["pairs"]["C_vs_A"] for row in arm["frames"]]
        if len(pairs)!=4 or not all(p["promising"] and p["peak_bytes_saved"]==0 for p in pairs):
            raise ValueError("pair gate")
        groups.append({x:dict(wins=sum(p[x]["wins"] for p in pairs),
                               paired_saved_ms=[p[x]["paired_ms_saved"] for p in pairs],
                               reduction_pct=[p[x]["median_time_reduction_pct"] for p in pairs])
                       for x in ("wall","device")})
    best=max(s for g in groups for s in g["wall"]["paired_saved_ms"])
    return dict(what_if_only=True,net_model_result=False,frames=groups,
                assumed_constant_ms_per_layer=best,
                Q32=project(q32,s32["eligible_steps"],best),
                Q64=project(q64,s64["eligible_steps"],best))


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1])),sort_keys=True,allow_nan=False))

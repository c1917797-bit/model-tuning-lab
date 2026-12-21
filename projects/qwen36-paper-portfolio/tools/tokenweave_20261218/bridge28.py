"""Read-only cross-service trace of two independently generated Q32 controls.
No raw inputs, page addresses or generated tokens leave the machine.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
SOURCES=[
    ("tw28-drift.XQd0w6Jl","ff0b4b086bfe46f33eeb048184655345d3b6509047df0006f6979bf0921fac76","tw28-drift-audit.json","4d7c67f0f37fadcd8a7ca6073e9aa49340b4d07e14b33bd1d425a627fd02049b"),
    ("tw28-exact.P8HAmnRi","56d5ad3496f6e9a1e9e9cdda426bcaa922bc1e9956255b5da4263d4de8812a07","tw28-exact-audit.json","aa11ed33bf91a9a548e182faac3fdd938edd4bb081f04e3ef3ab831744bdada1"),
]
FIELDS=("input","local","after")


def require(ok,why):
    if not ok:
        raise ValueError(why)


def verified(f,h):
    data=f.read_bytes()
    require(not f.is_symlink() and sha256(data).hexdigest()==h,"evidence drift")
    return data


def load(root,item):
    name,h,a,k=item
    files={x[66:]:x[:64] for x in verified(HERE/(name+".evidence"),h).decode().splitlines()}
    doc=json.loads(verified(HERE/a,k))
    require(doc["input_observation_complete"] and doc["repeat_complete"] and
            doc["dispatch_binding_passed"] and (root/name/"exit_code").read_text().strip()=="0",
            "incomplete source")
    rows=[]
    for rank in range(4):
        path=f"Aobs/q38_observe/sample-{rank}.jsonl"
        b=verified(root/name/path,files["./"+path])
        f=json.loads(b.splitlines()[823])
        require(len(f["rows"])==13 and f["rows"][11][1:3]==[33245,2],"slot or step")
        d=f["dispatch26"]
        require([(v["layer"],v["kind"]) for v in d["projections"]]==
                [(layer,kind) for layer in range(64) for kind in ("o","down")],"projection order")
        require([v["layer"] for v in d["drift28"]]==[v["layer"] for v in d["score_calls"]]
                ==list(range(3,64,4)),"attention order")
        require(all(p["sampled_inputs_stable"] for p in doc["dispatch"]["A"]["ranks"][rank]["drift28"]),
                "input drift in a sampled boundary")
        rows.append(f)
    return rows,doc["A1_trace"]["http"]


def measure(root):
    (left,a),(right,b)=[load(root,s) for s in SOURCES]
    results=[]
    for rank,(l,r) in enumerate(zip(left,right)):
        require(l["rows"]==r["rows"]==left[0]["rows"],"layout mismatch")
        x,y=l["dispatch26"],r["dispatch26"]
        changes=[]
        for i,j in zip(x["projections"],y["projections"]):
            require(i["height"]==j["height"]==25,"matrix height mismatch")
            delta=[k for k in FIELDS if i[k]!=j[k]]
            if delta:
                changes.append([i["layer"],i["kind"],delta])
        pairs=list(zip(x["drift28"],y["drift28"]))
        for u,v in pairs:
            require(u["layer"]==v["layer"] and u["slot"]==v["slot"]==11 and
                    len(u["output_pairs"])==len(v["output_pairs"])==6,"attention pair")
        q={k:[u["layer"] for u,v in pairs if u["snapshots"][0][k]!=v["snapshots"][0][k]]
           for k in ("query","query_pair","positions","block_table","target_blocks")}
        first=[u["layer"] for u,v in pairs if u["output_pairs"][0]!=v["output_pairs"][0]]
        u,v=pairs[13]
        row,col=x["score_calls"][13],y["score_calls"][13]
        require(u["layer"]==55 and u["snapshots"][0]["meta"]["kv_start"]>0 and
                v["snapshots"][0]["meta"]["kv_start"]==0,"scope")
        details=dict(target_draft_kv=all(u["snapshots"][0][k][f]==v["snapshots"][0][k][f]
                                        for k in ("key","value") for f in ("target","draft")),
                     isolated_outputs_equal=row["single"]==col["single"],
                     all_rows_vs_exact_original=[[z==col["full"][0] for z in r0["full"]] for r0 in (row,col)],
                     slot11_vs_exact_original=[[z==v["output_pairs"][0] for z in r0["output_pairs"]] for r0 in (u,v)],
                     first_repeat_delta=row["repeats"][0])
        results.append(dict(rank=rank,physical=rank+2,first_two_projection_changes=changes[:2],
                            query_and_metadata_changes=q,slot11_changes=first,layer55=details))
    return dict(sources=SOURCES,step=823,slot=11,ranks=results,measured_exact=[a["measured_exact"],b["measured_exact"]],
                changes_against_original=b["differences"],full_prior_prefix_compared=False,formal=False)


if __name__=="__main__":
    print(json.dumps(measure(Path(sys.argv[1])),sort_keys=True,allow_nan=False))

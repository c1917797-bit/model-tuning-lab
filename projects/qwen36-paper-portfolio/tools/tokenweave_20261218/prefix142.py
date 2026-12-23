"""Audit only a fixed response prefix of the live S141 job. No generation or scoring authority."""
from pathlib import Path
import json
import re
import sys
import os
import subprocess
from collections import Counter
import full141 as v
from smoke57 import need, pin, ROLES


def audit(d, arm, n):
    t, data = v.selected(d)
    o, rb, w, f, cat, spec, items = data
    need(arm in ROLES and 1 <= n <= len(items), "prefix")
    owner, = d.parent.glob("tw141-q1"+arm.lower()+".*")
    root = owner/ROLES[arm]
    path = root/"ENTRY_PLAN.json"
    plan = t.q.read(path)
    expected, files = v.entry(t, arm, root, plan["port"], data)
    need(expected == plan, "runtime")
    if arm == "B":
        t.q.check_site(root, files)
    folder = root/"shard-000"
    p = o.json_file(folder/"SHARD_PLAN.json")
    need(p == dict(owner=o.ref(path), phase="full", index=0, spec=spec,
                   rows=[row for row, _, _ in items]), "order")
    times, answers, nonce = [], [], None
    for j, (row, body, _) in enumerate(items[:n]):
        leaf = folder/("case-%05d" % j)
        wire = o.json_file(leaf/"HTTP_WIRE.json")
        rid = wire["client_request_id"]
        match = re.fullmatch("qwen38-v030-quality-([0-9a-f]{32})-%05d" % j, rid)
        need(match and (nonce is None or match[1]==nonce), "nonce")
        nonce = match[1]
        record = dict(id=row["id"],task=row["task"],request_ref=o.ref(leaf/"REQUEST.json"),
                      response_ref=o.ref(leaf/"RESPONSE.json"))
        rb.raw_response(w,leaf,record,o.ref(leaf/"HTTP_WIRE.json"),rid,body)
        ids,text,eos=w.planner.S.completion(record,row["task"],
                      dict(id=row["id"],prompt_token_ids=body["prompt"]),body["model"])
        times.append(wire["elapsed_seconds"])
        answers.append((row,ids,text,eos["finish_reason"]))
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="",TORCH_DEVICE_BACKEND_AUTOLOAD="0",
               HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    proc = subprocess.run([plan["argv"][0], "-B", str(Path(__file__).resolve()),"decode",str(d)],
                          input=json.dumps([y[1] for y in answers]),text=True,
                          env=env,stdout=subprocess.PIPE,timeout=140,check=True)
    need(json.loads(proc.stdout.strip().splitlines()[-1]) == [x[2] for x in answers], "decode")
    gold = rb.gold_sources(f)
    post = w.planner.S.S
    need(o.ref(post.__file__)==f["sources"]["postprocess"], "postprocess")
    decisions=[rb.grade(row,txt,gold,post)["correct"] for row,_,txt,_ in answers]
    need(all(type(v) is bool for v in decisions), "grade")
    return dict(owner=owner.name,arm=arm,prefix=n,correct=sum(decisions),full=False,
                reasons=dict(Counter(x[-1] for x in answers)),seconds=sum(times),
                tokens=sum(len(x[1]) for x in answers),paired=False)


if __name__=="__main__":
    if sys.argv[1]=="decode":
        import smoke57 as s
        from transformers import AutoTokenizer
        f,w,_=s.waves(Path(sys.argv[2]))
        m=f.json_file(f.READY)
        for it in f.json_file(f.check(m["tokenizer_compatibility"]))["release"]["target_assets"].values():
            f.check({k:v for k,v in it.items() if k!="raw_path"})
        tok=AutoTokenizer.from_pretrained(m["model_path"],local_files_only=True,trust_remote_code=False)
        rows=json.load(sys.stdin)
        need(1 <= len(rows) <= 128 and all(0<len(x)<=2048 for x in rows),"decoder scope")
        decoded=[w.planner.S.D.decode(tok,ids) for ids in rows]
        print(json.dumps(decoded,allow_nan=False))
    else:
        print(json.dumps(audit(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])), sort_keys=True))

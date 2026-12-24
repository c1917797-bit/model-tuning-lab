"""Check MMLU transport, frozen first-line decisions and formatting only. No fallback scoring."""
from pathlib import Path
import json
import re
import sys
import os
import subprocess
from collections import Counter
from hashlib import sha256

FINAL = re.compile(r"(?:(?:Answer|Final answer|Final Answer|answer):[ \t]*)?([ABCD])\.?")
BOLD = re.compile(r"(?:(?:Answer|Final answer|Final Answer|answer):[ \t]*)?\*\*([ABCD])\*\*\.?")
LINE = re.compile(r"\*\*(?:Answer|Final answer|Final Answer|answer):[ \t]*([ABCD])\*\*\.?")

def strict_line(txt):
    """Auxiliary last-line diagnostic only. No fallback, search, case conversion or key lookup."""
    lines=[x.strip() for x in txt.splitlines() if x.strip()]
    if not lines:
        return None
    for template in (FINAL,BOLD,LINE):
        match=template.fullmatch(lines[-1])
        if match:
            return match.group(1)
    return None

def supplemental(answers,results):
    summary=Counter()
    for (_,_,txt,reason),r in zip(answers,results,strict=True):
        label=strict_line(txt) if reason=="stop" else None
        if r["gold"] not in list("ABCD"):
            raise ValueError("gold")
        summary["unparsed" if label is None else "correct" if label==r["gold"] else "wrong"]+=1
    return dict(correct=summary["correct"],wrong=summary["wrong"],unparsed=summary["unparsed"],
                denominator=len(answers),acceptance=False)

def layout(txt,accepted):
    """Describe layout only. This never selects a label or reads the key."""
    lines=[x.strip() for x in txt.splitlines() if x.strip()]
    if not lines:
        return "empty"
    if accepted:
        return "accepted_long" if len(lines[0])>18 else "accepted_short"
    if len(lines)==1:
        return "rejected_single_line"
    if re.fullmatch(r"(?:\*\*)?(?:(?:Final )?[Aa]nswer:\s*)?(?:\*\*)?[A-D](?:\*\*)?\.?",lines[-1]):
        return "rejected_short_final_line"
    if re.search(r"\\boxed\{\s*(?:\\text\{)?[A-D]\}?\s*\}",lines[-1]):
        return "rejected_boxed_final_line"
    return "rejected_other_multi_line"


def audit(d, arm, n):
    home=d/"tw142-queue.utN3uESI"
    if sha256((home/"launch.sha256").read_bytes()).hexdigest()!="6d0f15b785a5ad8f209ae2ede0b087a5593ec4f3ca7d195583a138c3cc50b1a1":
        raise ValueError("manifest")
    subprocess.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=home,check=True)
    sys.path.insert(0,str(home))
    import serial142 as v, score142
    from smoke57 import need, ROLES
    t, data = v.selected(v.catalog_for(d),13)
    o, rb, w, f, cat, spec, items, idx = data
    need(arm in ROLES and 1 <= n <= len(items), "prefix")
    owner, = d.parent.glob("tw142-s013"+arm.lower()+".*")
    need(not owner.is_symlink() and spec['first_ordinal']==1483 and spec['task']=='MMLU','shard')
    root = owner/ROLES[arm]
    path = root/"ENTRY_PLAN.json"
    plan = t.q.read(path)
    expected, files = v.entry(t, arm, root, plan["port"], data)
    need(expected == plan, "runtime")
    if arm == "B":
        t.q.check_site(root, files)
    folder = root/"shard-013"
    p = o.json_file(folder/"SHARD_PLAN.json")
    need(p == dict(owner=o.ref(path), phase="full", index=13, spec=spec,
                   rows=[row for row, _, _ in items]), "order")
    times, answers, nonce = [], [], None
    for j, (row, body, _) in enumerate(items[:n],start=1483):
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
    proc = subprocess.run([plan["argv"][0], "-B", str(Path(score142.__file__).resolve()),"decode",str(d)],
                          input=json.dumps([y[1] for y in answers]),text=True,
                          env=env,stdout=subprocess.PIPE,timeout=140,check=True)
    need(json.loads(proc.stdout.strip().splitlines()[-1]) == [x[2] for x in answers], "decode")
    gold = rb.gold_sources(f)
    post = w.planner.S.S
    need(o.ref(post.__file__)==f["sources"]["postprocess"], "postprocess")
    results=[rb.grade(row,txt,gold,post) for row,_,txt,_ in answers]
    decisions=[v["correct"] for v in results]
    need(all(type(v) is bool for v in decisions), "grade")
    counts=Counter(layout(a[2],r["prediction"] is not None) for a,r in zip(answers,results,strict=True))
    return dict(owner=owner.name,arm=arm,prefix=n,correct=sum(decisions),full=False,
                extra_last_line=supplemental(answers,results),first=1483,manifest=o.ref(path)["sha256"],format_counts=dict(counts),
                scorer=f["sources"]["postprocess"]["sha256"],timing_formal=False,
                reasons=dict(Counter(x[-1] for x in answers)),seconds=sum(times),
                tokens=sum(len(x[1]) for x in answers),unparsed=sum(v["prediction"] is None for v in results),paired=False)

if __name__=="__main__":
    d,arm,n=sys.argv[1:]
    print(json.dumps(audit(Path(d).resolve(strict=True),arm,int(n)),sort_keys=True,allow_nan=False))

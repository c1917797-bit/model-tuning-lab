"""Read the actual MMLU prompt and choice format. Never replace the frozen score."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys

KEY="be93f09511ec13fb6ae869d53d8f2a46f55dc02768030a856c37fcbbbd34adea"
RULE="a3c40c6cbccaf908d093f63cc44843452e1eed44777c47df534325160de4de79"
FIRST=re.compile(r"^(?:Answer:\s*)?([ABCD])(?=$|[\s.)])")


def need(value,name):
    if not value:
        raise ValueError(name)


def prompt_stats(tok,rows):
    counts=Counter()
    for row in rows:
        s=tok.decode(row,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        user=s.rsplit("<|im_start|>user",1)[-1].split("<|im_end|>")[0]
        counts["count"]+=1
        counts["assistant"]+=int("<|im_start|>assistant" in s)
        counts["empty_closed_think"]+=int(bool(re.search(r"<think>\s*</think>\s*$",s)))
        counts["open_think"]+=int(bool(re.search(r"<think>\s*$",s)))
        counts["ends_answer"]+=int(user.strip().lower().endswith("answer:"))
        counts["options"]+=int(all(re.search(r"(?m)^[ \t]*\(?"+x+r"[.):]",user) for x in "ABCD"))
    return dict(counts)


def classify(txt,why,score,strict):
    """Report each rejection exactly once. Count truncations before inspecting the final line."""
    need(why==score["finish"] and why in ("stop","length"),"finish")
    lines=[x.strip() for x in txt.splitlines() if x.strip()]
    first=lines[0] if lines else ""
    m=FIRST.match(first)
    last=strict(txt) if why=="stop" else None
    need(score["missing"] is (m is None) and (score["last"] is None)==(last is None)
         and (m or not score["correct"]),"score mismatch")
    if m:
        return "accepted"
    if why=="length":
        return "length"
    if last:
        return "strict_final_only" if len(lines)==1 else "strict_final_after_text"
    if not lines:
        return "empty"
    if re.search(r"\\boxed\{\s*(?:\\text\{)?[A-D]\}?\s*\}",lines[-1]):
        return "boxed_final"
    return "other"


def summary(answers,scored,strict):
    hist=Counter()
    total=Counter()
    for (txt,why),score in zip(answers,scored,strict=True):
        need(sha256(txt.encode()).hexdigest()==score["text"],"answer hash")
        kind=classify(txt,why,score,strict)
        hist[kind]+=1
        total["count"]+=1
        total["missing"]+=int(score["missing"])
        total["correct"]+=int(score["correct"])
        total["length"]+=int(why=="length")
        total["explicit_think_markup"]+=int("<think>" in txt or "</think>" in txt)
        total["strict_scored"]+=int(score["last"] is not None)
        total["strict_correct"]+=int(score["last"] is True)
        total["strict_correct_in_missing"]+=int(score["missing"] and score["last"] is True)
    need(total["count"]>0 and total["missing"]==total["count"]-hist["accepted"],"coverage")
    return dict(histogram=dict(hist),totals=dict(total),diagnostic_only=True,lossless=False)


def audit(job,k,i,a):
    need(job.resolve(strict=True)==job and job.name=="tw180-release.PXYluumt" and
         sha256((job/"launch.sha256").read_bytes()).hexdigest()==KEY,"job")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=job,check=True)
    sys.path.insert(0,str(job))
    import release180 as r
    from contextlib import ExitStack
    # Fresh process per arm, no re-generation. Require the complete original scorer replay.
    sp.run([sys.executable,"-B",str(job/"release180.py"),"recheck",KEY,str(k),str(i),a],
           check=True,stdout=sp.DEVNULL,timeout=500)
    r.guard(KEY)
    f=job/str(k)/f"part-{i:03d}"/(a+".score.json")
    score=r.q.read(f)
    root=job.parent/score["owner"]/("native" if a=="A" else "candidate")
    entry=r.q.read(root/"ENTRY_PLAN.json")
    need(score["arm"]==a and score["profile"]==k and score["index"]==i and
         score["release"]==KEY and score["wheel"]==(None if a=="A" else r.u.WHEEL)
         and entry["generation"]["thinking_enabled_by_frozen_prompt"] is False,"arm")
    with ExitStack() as stack:
        t,data=r.batch.setup(stack,k,i)
        import mmlu159 as m
        r.batch.pin(Path(m.__file__),RULE)
        post=data[2].planner.S.S
        need(post.MMLU_LEADING.pattern==FIRST.pattern and post.MMLU_LEADING.flags==FIRST.flags,"first rule")
        model=data[3]["model_path"]
        prompts=[]
        answers=[]
        for name,group,body in r.batch.groups(data):
            path=root/name
            packet,uid,rows=r.batch.read_http(path,body,r.q.read(path/"HTTP.json")["rid"])
            prompts.extend(body["prompt"])
            answers.extend((txt,why) for ids,txt,why in rows)
    need(len(prompts)==len(answers)==score["spec"]["count"],"rows")
    report=summary(answers,score["scored"],m.strict_line)
    env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES="",TORCH_DEVICE_BACKEND_AUTOLOAD="0",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    out=sp.check_output([entry["argv"][0],"-B",str(Path(__file__).resolve()),"templates"],
                        input=json.dumps([model,prompts]),env=env,text=True,timeout=140)
    fmt=json.loads(out.splitlines()[-1])
    need(fmt["count"]==len(prompts),"templates")
    return dict(report,owner=score["owner"],wheel=score["wheel"],arm=a,profile=k,index=i,
                score=sha256(f.read_bytes()).hexdigest(),prompt=fmt,
                lengths=[min(map(len,prompts)),max(map(len,prompts))])


if __name__=="__main__":
    if sys.argv[1:]==["templates"]:
        from transformers import AutoTokenizer
        model,rows=json.load(sys.stdin)
        tok=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=False)
        result=prompt_stats(tok,rows)
    else:
        job,k,i,a=sys.argv[1:]
        result=audit(Path(job),int(k),int(i),a)
    print(json.dumps(result,sort_keys=True,allow_nan=False))

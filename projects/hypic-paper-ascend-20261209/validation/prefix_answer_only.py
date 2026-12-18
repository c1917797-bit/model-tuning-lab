"""Separate diagnostic. Every test input has the same 16K prefix and an intact question."""
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from derive_prefix_hot import derive, DEV1, DEV2
from prefix_quality import prepare, require, save, sha
from prefix_longbench import CHAT

BASE = Path(__file__).resolve().parent
INSTRUCTION = ("\nAnswer with exactly one capital letter, A, B, C, or D. "
               "Do not give reasoning or punctuation.")


def service_source(version):
    src = derive(BASE).replace('choices=("B",)', 'choices=("A", "B")')
    if version == 1:
        return src.replace(DEV2, DEV1).replace("dev2 wheel", "dev1 wheel")
    require(version == 2, "unknown version")
    return src


def build():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(BASE/"model/tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    config, _, bodies = prepare(BASE/"data.json", BASE/"127.json", "qwen38-27b", 16, 3)
    warm = json.loads((BASE/"manifest.json").read_bytes())["prompts"][0]
    rows = []
    for case, body in zip(config["cases"], bodies):
        prompt = json.loads(body)["messages"][0]["content"]
        pre, marker, _ = prompt.rpartition("Let’s think step by step.")
        require(marker and "(D)" in pre, "unexpected AIS template")
        tail = CHAT.format(pre.rstrip()+INSTRUCTION)
        ids = tok.encode(tail,add_special_tokens=False).ids
        n = len(ids)
        if n <= 16384:
            rows.append(dict(index=case["index"],prompt=warm[:-n]+ids,reference=case["reference"],chat_tokens=n))
    require(len(rows)>=8, "too few eligible prompts")
    save(BASE/"active.json",dict(warm=warm, rows=rows))
    print("diagnostic only",len(rows),sha((BASE/"active.json").read_bytes()))
    for v in (1,2):
        name = f"answer_only_{v}.py"
        cmd = (BASE/"run_qa.sh").read_text().replace("prefix_quality_service.py",name)
        with (BASE/name).open("xb") as out:
            out.write(service_source(v).encode())
        with (BASE/f"run_answers_{v}.sh").open("xb") as out:
            out.write(cmd.encode())


def test(a, b, wheel, version):
    from audit_prefix_service import service, read
    from audit_prefix_quality import initial_events, inspect_responses, confirm_hot
    left, no_wheel = service(a,"A")
    right, installed = service(b,"B")
    require(no_wheel is None and not (a/"prefix").exists() and
            installed==sha(wheel.read_bytes())=={1:DEV1,2:DEV2}[version], "package")
    for plan, v in ((left,2),(right,version)):
        require(plan.pop("launcher")==sha(service_source(v).encode()), "launcher")
    require(left==right and left["inputs"]==sha((BASE/"active.json").read_bytes()) and
            left["active"]==sha((BASE/"prefix_active_check.py").read_bytes()), "pair settings")
    with ZipFile(wheel) as z:
        initial_events(b, sha(z.read("hypic_prefix/boundary.py")), "pre-challenge")
    fixture = read(BASE/"active.json")
    count = len(fixture["rows"])
    x, y = [inspect_responses(path,fixture,count) for path in (a,b)]
    confirm_hot(b,y)

    def option(path, row):
        text = read(path/"challenge"/(str(row["index"])+".body"))["choices"][0]["text"].strip()
        return text if row["finish"]=="stop" and re.fullmatch("[ABCD]",text) else None

    details = []
    for item,l,r in zip(fixture["rows"], x, y):
        require(l["request_sha256"]==r["request_sha256"],"different requests")
        u,v = option(a,l),option(b,r)
        details.append(dict(index=l["index"], valid_a=u is not None,valid_b=v is not None,
                            a=u==item["reference"],b=v==item["reference"],
                            agree=u is not None and u==v,ids_equal=bool(l["ids"]) and l["ids"]==r["ids"],
                            a_tokens=l["completion_tokens"],b_tokens=r["completion_tokens"]))
    fields = ("valid_a","valid_b","a","b","agree","ids_equal","a_tokens","b_tokens")
    return dict(n=count,hot_per_rank=count,wheel=installed,
                totals={key:sum(row[key] for row in details) for key in fields},
                diff=[r for r in details if not r["agree"] or not r["ids_equal"]])


if __name__=="__main__":
    if sys.argv[1:]==["build"]:
        build()
    elif sys.argv[1]=="audit":
        print(json.dumps(test(*map(Path,sys.argv[2:5]),int(sys.argv[5]))))
    else:
        raise SystemExit("use build or audit A B WHEEL VERSION")

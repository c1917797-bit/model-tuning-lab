"""Bind two historical failure cohorts to the common stock ASGI admission test."""
from pathlib import Path
import sys
import derive278


def render(base,k,stage):
    if k not in (32,64) or type(stage)!=int or not 281<=stage<=299:
        raise ValueError("configuration")
    src=base if k==32 else derive278.render(base)
    before="277" if k==32 else "278"
    i=14 if k==32 else 17
    def edit(a,b,n=1):
        nonlocal src
        if src.count(a)!=n:
            raise ValueError(a)
        src=src.replace(a,b)
    edit("tw"+before+"-","tw"+str(stage)+"-",4)
    edit("control"+before+".py","control"+str(stage)+".py")
    edit("S"+before+"-stock-submission","S"+str(stage)+"-middleware")
    edit("import arrival277 as transport","import ingress281 as transport")
    edit("SOURCES={",'''SOURCES={
    "entrypoints/serve/middleware/register.py":"cff2d2c00e16f45a942eb1c1ef591834cb58d34ec9eefb3269f9134c4b1087bf",
    "v1/engine/output_processor.py":"e47b86cd69ce1c1e3f53dac655eaa75c32a4057d10f4a1db16bb83a397f2a329",
    "v1/engine/input_processor.py":"c8abd8e4e14d99929d45a7ff3b2a74898269c5e2a7fa30b826623ee85e4ce813",''')
    if k==32:
        edit("32,122","32,14",3)
        edit("[32,32,26,1]","[32]*12+[1]")
        edit("len(frames)==3","len(frames)==12")
        edit("==90","==384",2)
        edit("count=90","count=384")
    else:
        edit("64,116","64,17",3)
        edit("    part=prior(64,17)","    ORDER[64,17]=release.PINS[17]\n    part=prior(64,17)")
    edit("orig=r.N/ref","orig=host.OLD/ref")
    edit('    frozen=q.read(part/"plan.json")',f'''    plan.update(baseline=t.q.digest(host.OLD/"tw170-batch.8gufva77/{k}/part-{i:03d}/results.sha256"),
                supplement="d9228ac7b74c054b14828ada4890336bf2fc881be8951ff89000fe3dcf776b6e")
    frozen=q.read(part/"plan.json")''')
    edit('added_env={"VLLM_SERVER_DEV_MODE":"1"}','added_env=transport.EXTRA,middleware_dir=str(transport.SITE)')
    edit('["argv"][:-5]','["argv"][:-4]',2)
    edit('a["argv"][-5:]','a["argv"][-4:]')
    edit('    rec["audit_proof"]','    rec["eligible_rows"]=transport.shape(frames)\n    rec["audit_proof"]')
    edit('return rec["first"]["identical"] and rec["first"]["geometry"]',
         '''return bool(rec["first"] and rec["first"]["identical"] and rec["first"]["geometry"])''')
    edit('                if a=="A2" and not stable(rec):',
         '''                if not rec["eligible_rows"]:
                    break
                if a=="A2" and not stable(rec):''')
    compile(src,"control"+str(stage)+".py","exec")
    return src


if __name__=="__main__":
    folder=Path(__file__).resolve().parent
    k,n=map(int,sys.argv[1:])
    code=render((folder/"control277.py").read_text(encoding="utf-8"),k,n)
    with (folder/f"control{n}.py").open("x",encoding="utf-8",newline="\n") as f:
        f.write(code)

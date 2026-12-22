"""Fixed-input TP4 intervention at position zero of all 32 Q64 requests.

Owner runs only on yyp. No token forcing, batching policy or service changes.
The all-reduce only sees a reconstructed local word vector and zero filler.
Historical input and output digests are independent acceptance controls.
"""
import argparse
from datetime import timedelta
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re

from record34 import check, digest, payload

HERE = Path(__file__).resolve().parent
SOURCES = ("record34.py","reconstruct34.py","reduce34.py","reduce34_owner.sh",
           "embed24.py","conv24.py","tw_capture.py")
ARCHIVE = "8a52287a6898e75a29d9c91cfcc016956df13e40231b01fe31c2d0fff6fdf959"
SIDES = ("A","R","C")
FOCUS = "request-13"


def sha(path):
    check(not path.is_symlink() and path.is_file(), "unsafe file")
    return digest(path.read_bytes())


def placements(case):
    points = {}
    for key in SIDES:
        loc = case["observations"][key]["loc"]
        points[key] = [loc["length"],loc["local"]]
    if case["key"] == FOCUS:
        check(points == {"A":[7176,3592],"R":[7180,5388],"C":[2304,1731]}, "focus geometry")
        points.update(Ar=[7176,5388], Ra=[7180,3592], Al=[7176,3588], Rl=[7180,3588],
                      Ah=[7176,5384], Rh=[7180,5384])
    check(all(0 <= j < n <= 8064 for n,j in points.values()), "invalid placement")
    return points


def plan(archive):
    import reconstruct34
    check(sha(archive)==ARCHIVE, "archive")
    rows = json.loads(archive.read_bytes())["rows"]
    check(len(rows)==32 and set(x["key"] for x in rows)=={f"request-{i:02}" for i in range(32)},
          "request coverage")
    for x in rows:
        loc=x["observations"]["A"]["loc"]
        check(loc["start"]==0 and 3<=loc["q"]<=8064 and loc["total"]==loc["length"],
              "first block geometry")
        check(sha(Path(x["path"]))==x["sha"], "request")
    data=dict(archive=ARCHIVE,points={x["key"]:placements(x) for x in rows},
              pins={k:sha(HERE/k) for k in SOURCES},model=reconstruct34.manifest(),
              ranks=[2,3,4,5],tp=4,repeat="reverse",formal=False)
    return dict(data,pin=digest(json.dumps(data,sort_keys=True,allow_nan=False).encode()))


def read_plan(file,pin):
    cfg=json.loads(file.read_bytes())
    check(cfg.pop("pin")==pin==digest(json.dumps(cfg,sort_keys=True,allow_nan=False).encode()),
          "owner plan drift")
    check(cfg["pins"]=={k:sha(HERE/k) for k in SOURCES} and cfg["archive"]==ARCHIVE, "source")
    return cfg


def vector(t,v,width):
    check(tuple(v.shape)==(width,) and v.dtype==t.bfloat16, "BF16 ABI")
    cpu=v.detach().contiguous().cpu()
    check(bool(t.isfinite(cpu).all().item()), "nonfinite")
    return cpu.view(t.uint8).numpy().tobytes()


def replay(t,dist,local,points):
    copies = {}
    for order in (list(points),list(reversed(points))):
        for label in order:
            n,row=points[label]
            mat=local.new_zeros((n,5120))
            mat[row].copy_(local)
            dist.all_reduce(mat)
            b=vector(t,mat[row],5120)
            copies.setdefault(label,[]).append(b)
            del mat
    def changes(a,b):
        aa,bb=memoryview(copies[a][0]).cast("H"),memoryview(copies[b][0]).cast("H")
        return sum(i!=j for i,j in zip(aa,bb))
    pairs=[("A","R"),("R","C")]
    if "Ar" in points:
        pairs.extend([("A","Ar"),("R","Ra"),("A","Ra"),("R","Ar"),("Al","Rl"),("Ah","Rh")])
    return dict(sums={k:[digest(u) for u in vs] for k,vs in copies.items()},
                delta={a+"_"+b:changes(a,b) for a,b in pairs})


def run(opt):
    import reconstruct34
    import tw_capture
    rank=int(os.environ["LOCAL_RANK"])
    check(0<=rank<4 and int(os.environ["RANK"])==rank and
          os.environ["WORLD_SIZE"]==os.environ["LOCAL_WORLD_SIZE"]=="4" and
          os.environ["ASCEND_RT_VISIBLE_DEVICES"]=="0,1,2,3" and
          os.environ["HCCL_DETERMINISTIC"]=="true" and
          os.environ["TORCHELASTIC_RESTART_COUNT"]=="0", "world")
    check(opt.out==Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve()/"results"
          and not opt.out.is_symlink() and not opt.out.stat().st_mode&0o077, "owner")
    cfg=read_plan(opt.plan,opt.pin)
    check(sha(opt.archive)==cfg["archive"], "archived services")
    rows=json.loads(opt.archive.read_bytes())["rows"]
    import torch as t
    import torch_npu
    from torch import distributed as dist
    from vllm_ascend.utils import bootstrap_custom_op_env,enable_custom_op
    bootstrap_custom_op_env()
    t.set_num_threads(1)
    t.npu.set_device(rank)
    check(tw_capture.physical(rank)==rank+2, "physical mapping")
    enable_custom_op()
    worker=reconstruct34.setup(t,rank,cfg["model"])
    dist.init_process_group("hccl",init_method="env://",timeout=timedelta(seconds=180))
    try:
        check(dist.get_rank()==rank and dist.get_backend()=="hccl" and dist.get_world_size()==4,"hccl")
        with t.inference_mode(),(opt.out/f"rank-{rank}.jsonl").open("x",buffering=1) as log:
            head=dict(rank=rank,physical=rank+2,pid=os.getpid(),pin=opt.pin,
                      torch=str(t.__version__),torch_npu=str(torch_npu.__version__),
                      stack=[version(k) for k in ("vllm","vllm-ascend")],hccl="true")
            print(json.dumps(head,sort_keys=True),file=log)
            for x in rows:
                key=x["key"]
                request,ids=payload(Path(x["path"]))
                check(request==x["sha"] and placements(x)==cfg["points"][key], "frame drift")
                loc=x["observations"]["A"]["loc"]
                act,y=worker(ids,loc["row"],loc["total"],loc["q"])
                obs=dict(key=key,x=digest(vector(t,act[0],1536)),y=digest(vector(t,y[0],5120)))
                obs.update(replay(t,dist,y[0],cfg["points"][key]))
                print(json.dumps(obs,sort_keys=True),file=log)
                del act,y
    finally:
        dist.destroy_process_group()


def judge(rows,docs,pin):
    check(len(rows)==32 and len(docs)==4, "incomplete sample")
    checks={k:0 for k in ("input","local","repeat","replicas","A","R","C","pair")}
    failures=[]
    heads=[d[0] for d in docs]
    for i,doc in enumerate(docs):
        h=doc[0]
        check((h["rank"],h["physical"],h["pin"],h["hccl"])==(i,i+2,pin,"true") and
              len(doc)==33 and all(h[k]==heads[0][k] for k in ("torch","torch_npu","stack"))
              and all(x.startswith("0.30.0") for x in h["stack"]) and len(h["stack"])==2,
              "rank, stack or owner")
    check(len(set(h["pid"] for h in heads))==4, "pid")
    def score(key,which,ok):
        if ok:
            checks[which]+=1
        else:
            failures.append([key,which])
    changes=0
    focus=None
    for j,item in enumerate(rows,1):
        key=item["key"]
        ref=item["observations"]
        pts=placements(item)
        results=[d[j] for d in docs]
        base=results[0]
        for i,v in enumerate(results):
            check(v["key"]==key and set(v["sums"])==set(pts), "unexpected geometry")
            score(key,"input",all(v["x"]==s["inputs"][i] for s in ref.values()))
            score(key,"local",all(v["y"]==s["local_sums"][i] for s in ref.values()))
            for k,hashes in v["sums"].items():
                check(len(hashes)==2 and all(re.fullmatch(r"[a-f0-9]{64}",h) for h in hashes), "digest")
                score(key,"repeat",hashes[0]==hashes[1])
                if i:
                    score(key,"replicas",hashes==base["sums"][k])
                if k in SIDES:
                    score(key,k,hashes[0]==ref[k]["reduced"])
            check(v["delta"]==base["delta"], "rank count mismatch")
        cnt=base["delta"]
        expected={"A_R","R_C"}
        if key==FOCUS:
            expected.update({"A_Ar","R_Ra","A_Ra","R_Ar","Al_Rl","Ah_Rh"})
            focus=cnt
        check(set(cnt)==expected, "missing contrasts")
        for pair,value in cnt.items():
            a,b=pair.split("_")
            check(type(value) is int and 0<=value<=5120 and
                  (value==0)==(base["sums"][a][0]==base["sums"][b][0]),"word count")
        changes+=int(cnt["A_R"]>0)
        score(key,"pair",(cnt["A_R"]>0)==(ref["A"]["reduced"]!=ref["R"]["reduced"]) and cnt["R_C"]==0)
    check(focus is not None, "missing target")
    return dict(checks=checks,failures=failures,all_exact=not failures,changed=changes,
                unique_local=len(set(tuple(r["observations"]["A"]["local_sums"]) for r in rows)),
                focus=focus,versions={k:heads[0][k] for k in ("torch","torch_npu","stack")},
                scope="Q64 first position only, isolated, other rows zero",formal=False,
                model_acceptance=False,accuracy=False)


def audit(archive,pin,out):
    cfg=plan(archive)
    check(pin==cfg["pin"] and (out.parent/"exit_code").read_text().strip()=="0","owner or cfg")
    check(not out.is_symlink() and out.name=="results" and not out.stat().st_mode&0o077, "permissions")
    files=[out/f"rank-{i}.jsonl" for i in range(4)]
    check(set(out.iterdir())==set(files),"receipt files")
    pins=[sha(f) for f in files]
    docs=[[json.loads(line) for line in f.read_bytes().splitlines()] for f in files]
    result=judge(json.loads(archive.read_bytes())["rows"],docs,pin)
    result.update(pin=pin,receipts=pins)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("archive",type=Path)
    cli.add_argument("results",type=Path,nargs="?")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--plan",type=Path)
    cli.add_argument("--pin")
    opt=cli.parse_args()
    if opt.out:
        check(opt.pin and opt.plan and not opt.results,"worker arguments")
        run(opt)
    else:
        check(bool(opt.results)==bool(opt.pin) and not opt.plan,"plan or audit")
        v=audit(opt.archive,opt.pin,opt.results) if opt.results else plan(opt.archive)
        print(json.dumps(v,sort_keys=True,allow_nan=False))
        if opt.results and not v["all_exact"]:
            raise SystemExit(2)

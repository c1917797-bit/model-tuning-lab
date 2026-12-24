"""An independent native response at the release's inferred admission order.

A bounded diagnostic only. The API window sees prompt hashes, never responses.
Native attention, GDN, scheduler, logits, sampling and MTP are unmodified.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys

import audit_wave
import blocks50
import natural22
import order174
import tw_wave
import long174 as diag
from long174 import check, digest, lease, profile, read, runner, save, score, stage160, tag

HERE=Path(__file__).resolve().parent
# Q32 passed its transport check in S174. The first Q64 arm timed out.
# Only accept the independently sealed Q64 job with the corrected diagnostic clock.
SOURCES={32:("tw174-check.Ozx7gRpJ","cac9a5211bd6fabd7446956d5590078abe1a8962c787596c8052877cd3374aa5"),
         64:("tw174-check.GVFrpp0E","0adb0eb28835227085de7e331417572aafd35be02eef33681a7e641945653761")}
INTENT="controlled-native-enqueue"
OPTION=blocks50.OPTION


def label(k):
    return f"tw176-order{k}-"+HERE.name.split(".")[-1].lower()


def layout(keys,digests,order):
    check(len(keys)==len(set(keys))==len(digests)==len(set(digests))==34 and
          len(order)==32 and set(order)==set(keys[2:]),"membership")
    lookup=dict(zip(keys,digests,strict=True))
    check(all(re.fullmatch("[a-f0-9]{64}",v) for v in digests),"prompt digest")
    return [lookup[k] for k in [*keys[:2],*order]]


def package(ordered):
    return {"tw_wave.py":natural22.render(ordered),
            "q38_wave-0.1.dist-info/METADATA":b"Metadata-Version: 2.1\nName: q38-wave\nVersion: 0.1\n",
            "q38_wave-0.1.dist-info/entry_points.txt":b"[vllm.general_plugins]\nq38_wave = tw_wave:register\n"}


def install(site,files,create=False):
    if create:
        site.mkdir(mode=0o700)
        for name,value in files.items():
            (site/name).parent.mkdir(exist_ok=True)
            with (site/name).open("xb") as f:
                f.write(value)
    check(site.resolve(strict=True)==site and
          all(not x.is_symlink() and (x.is_dir() or x.relative_to(site).as_posix() in files)
              for x in site.rglob("*")) and
          all((site/n).read_bytes()==v for n,v in files.items()),"control payload")
    return {n:sha256(v).hexdigest() for n,v in files.items()}


def capacity(root,k,expected=None):
    text="\n".join((root/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
    overrides=re.findall(r"Overriding num_gpu_blocks=(\d+) with num_gpu_blocks_override=(\d+)",text)
    if k==32:
        check(not overrides,"unexpected override")
        return None
    sizes={int(x.replace(",","")) for x in re.findall(
        r"NPU KV cache size:\s+([0-9,]+) tokens, Maximum concurrency for 66,048 tokens",text)}
    check(k==64 and len(sizes)==1,"capacity")
    usage=[json.loads(r)["values"]["kv_cache_usage_perc"]
           for r in (root/"capacity.jsonl").read_bytes().splitlines()]
    stats=blocks50.resolve(usage,sizes.pop())
    if expected is None:
        check(not overrides,"source override")
    else:
        check(overrides and stats["blocks"]==expected and
              all(int(n)>=expected==int(m) for n,m in overrides),"override")
    return stats["blocks"]


def release_source(parent,k):
    check(k in SOURCES,"profile")
    name,pin=SOURCES[k]
    folder=parent/name
    check(folder.resolve(strict=True)==folder and digest(folder/"launch.sha256")==pin,"launch")
    tag=f"tw174-long{k}-"+name.split(".")[-1].lower()
    return folder,pin,tag


def source(t,plan,stamp):
    k=t.k
    folder,_,free_tag=release_source(HERE.parent,k)
    record=folder/f"result-{k}.json"
    result=read(record)
    check(digest(record)==read(HERE/"target.json")[str(k)],"unreviewed case")
    check(result["diagnostic_only"] and not result["formal"] and result["wheel"]==diag.WHEEL
          and result["profile"]==k and result["common"]==plan["common"] and
          result["vs_native"]["measured_exact"]<32,"no eligible free mismatch")
    owner,=HERE.parent.glob(free_tag+".*")
    check(owner.name==result["owner"] and owner.resolve()==owner and
          digest(owner/"SHA256SUMS")==result["manifest"] and lease.closed(t,owner)==stamp,"source owner")
    score.qa.closed(owner)
    path=owner/"candidate"
    check((owner/"stdout.log").read_text().splitlines().count("DIAGNOSTIC_TREE "+runner.tree(path))==1,
          "source tree")
    data=order174.packets(path,k,result["client"])
    ordered=layout(t.h.KEYS,list(map(tw_wave.content,t.prompts)),data["order"])
    return digest(record),ordered,capacity(path,k),data,result


def entry(t,plan,root,port,key,stamp,src,create=False):
    result,ordered,pool,_,_=src
    common=plan["runtime"]["common_server"]
    args=common["argv_template"].copy()
    args[args.index("--port")+1]=str(port)
    check(root.name=="native" and profile(args,t.k)==common and
          not any(x.split("=")[0].replace("_","-")==OPTION for x in args) and
          t.env["VLLM_PLUGINS"]==t.h.BASE and "q38_weave" not in t.h.BASE and "q38_wave" not in t.h.BASE and
          not {"PYTHONPATH","Q38_WEAVE_MODE","Q38_WEAVE_DIR","Q38_WAVE"}.intersection(t.env),"stock")
    if t.k==64:
        args.extend([OPTION,str(pool)])
    site=root/"site"
    pins=install(site,package(ordered),create)
    delta=dict(PYTHONPATH=str(site),VLLM_PLUGINS=t.h.BASE+",q38_wave",Q38_WAVE=str(root/"q38_wave"))
    env=dict(t.env,**delta)
    return dict(intent=INTENT,profile=t.k,owner=root.parent.name,arm="native",formal=False,
                common=plan["common"],launch=key,main=stamp,source=result,port=port,
                argv=args,plugins=pins,order_hash=tag(ordered),pool=pool,plugin_env=delta,
                base_env=score.q.sha_env(t.env),env=score.q.sha_env(env)),env


def serve(t,plan,key,stamp,src):
    owner=t.h.owner_dir()
    meta,start,left=lease.live(t,owner)
    check(owner.parent==HERE.parent and owner.name.startswith(label(t.k)+".")
          and meta==stamp and left>diag.LIMIT[t.k]+300,"admission")
    root=owner/"native"
    root.mkdir(mode=0o700)
    (root/"q38_wave").mkdir(mode=0o700)
    port=t.h.open_port()
    spec,env=entry(t,plan,root,port,key,stamp,src,True)
    save(root/"ENTRY_PLAN.json",spec)
    def capture():
        check(entry(t,plan,root,port,key,stamp,src)==(spec,env),"changed")
        print("control-ready",owner.name,flush=True)
        os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
        diag.collect(t,root,port,start+diag.LIMIT[t.k],tag(spec),intent=INTENT)
    runner.serve(t,root,spec["argv"],env,port,capture)
    check(entry(t,plan,root,port,key,stamp,src)==(spec,env),"post")
    print("CONTROL_TREE",runner.tree(root),flush=True)


def outcome(original,replay):
    comparison=order174.compare(original,replay)
    widths=all(original["rows"][k]["widths"]==replay["rows"][k]["widths"]
               for k in order174.fc.KEYS[2:])
    return dict(comparison=comparison,same_packet_widths=widths,
                same_frames=original["frames"]==replay["frames"],
                all_ids_equal=comparison["matched"]==32,formal=False,
                worker_layout_observed=False,free_lossless=False,state_equivalence=False)


def audit(t,plan,key,stamp,src):
    owner,=HERE.parent.glob(label(t.k)+".*")
    score.qa.closed(owner)
    check(owner.resolve()==owner and lease.closed(t,owner)==stamp and not (owner/"candidate").exists(),"owner")
    path=owner/"native"
    log=owner/"stdout.log"
    check((owner/"SHA256SUMS").read_text().splitlines().count(digest(log)+"  stdout.log")==1 and
          log.read_text().splitlines().count("CONTROL_TREE "+runner.tree(path))==1,"tree")
    spec=read(path/"ENTRY_PLAN.json")
    check(spec==entry(t,plan,path,spec["port"],key,stamp,src)[0] and
          read(path/"cleanup.json")==dict(pid=read(path/"pid.json")["pid"],server_exit=0),"service")
    result=read(path/"client/CLIENT_RESULT.json")
    check(result["intent"]==INTENT and result["diagnostic_only"] and result["binding"]==tag(spec),"intent")
    stats,_=score.readback(t,path,"A")
    check(capacity(path,t.k,src[2])==src[2],"pool")
    rows=order174.packets(path,t.k,stats["client_sha256"])
    pin=spec["plugins"]["tw_wave.py"]
    trace=path/"q38_wave"
    a,api,ah=audit_wave.stream(trace,"api",pin)
    b,core,bh=audit_wave.stream(trace,"core",pin)
    check(a!=b and len(list(trace.iterdir()))==2,"traces")
    cases=dict(zip(map(tw_wave.content,t.prompts),(rows["rows"][k] for k in t.h.KEYS),strict=True))
    _,_,info=natural22.validation(src[1])(api,core,cases,t.k*1024)
    base,_=score.historical(t,"A")
    native=order174.packets(t.d.parent/base["owner"]/"native",t.k,base["client_sha256"])
    check(base["warm_apc"]==stats["warm_apc"] and base["owner"]==src[-1]["native"],"baseline")
    return dict(profile=t.k,owner=owner.name,entry=tag(spec),source=src[0],
                manifest=digest(owner/"SHA256SUMS"),client=stats["client_sha256"],
                api=ah,core=bh,order=info,blocks=src[2],vs_base=order174.compare(native,rows),
                **outcome(src[3],rows))


def main(action,d,k,key):
    check(HERE.name.startswith("tw176-control.") and digest(HERE/"launch.sha256")==key,"program")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=HERE,check=True)
    t=score.context(d,k)
    plan=stage160.bound(t,d/"tw160-preflight.SNAKLqFd")
    _,stamp=lease.bound(d.parent,HERE.parent)
    src=source(t,plan,stamp)
    if action=="run":
        serve(t,plan,key,stamp,src)
        return
    if action=="audit":
        obj=audit(t,plan,key,stamp,src)
    else:
        check(action=="preflight","command")
        # Re-run the frozen release auditor, including four rank numerical evidence.
        original,pin,_=release_source(HERE.parent,k)
        raw=sp.check_output([sys.executable,"-B",str(original/"long174.py"),"audit",str(d),str(k),pin],cwd=original,timeout=400)
        check(raw==(original/f"result-{k}.json").read_bytes(),"free source audit")
        import tempfile
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)/"native"
            root.mkdir()
            spec,_=entry(t,plan,root,12345,key,stamp,src,True)
            obj=dict(profile=k,label=label(k),arm="native",source=spec["source"],pool=src[2],
                     order_hash=spec["order_hash"],formal=False)
    print(json.dumps(obj,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    os.umask(0o077)
    action,d,k,key=sys.argv[1:]
    main(action,Path(d),int(k),key)

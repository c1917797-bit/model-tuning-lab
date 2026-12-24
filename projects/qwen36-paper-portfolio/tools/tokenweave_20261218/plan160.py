"""Create read-only trial plans, not a timing or an admission receipt. Run once per profile."""
from pathlib import Path, PurePosixPath
from hashlib import sha256
import json
import sys
import os

import score157 as score
from q64_audit import check, digest, read
import weights160

LEGACY="7d50b1931a71628dd0dc788fd078f47ce6fd33dc0c7505904385a178457f99ee"
IMAGE="sha256:74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db"

def tag(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()

def profile(argv,k):
    check(k in (32,64) and "--enforce-eager" not in argv and not any("profiler" in a for a in argv),"graph")
    def one(name):
        check(argv.count(name)==1 and argv.index(name)+1<len(argv),"missing or duplicate "+name)
        return argv[argv.index(name)+1]
    nums={"--tensor-parallel-size":4,"--max-num-seqs":32,"--max-num-batched-tokens":8064,
          "--max-model-len":1024*k+512,"--seed":0}
    check(all(one(n)==str(x) for n,x in nums.items()) and one("--host")=="127.0.0.1"
          and one("--served-model-name")=="qwen38-27b" and one("--gpu-memory-utilization")=="0.94"
          and one("--dtype")=="bfloat16" and one("--mamba-cache-mode")=="align"
          and one("--mamba-ssm-cache-dtype")=="float32" and one("--kv-cache-dtype")=="auto","server")
    flags=["--no-async-scheduling","--enable-prefix-caching","--enable-chunked-prefill",
           "--language-model-only","--enable-logging-iteration-details","--enable-prompt-tokens-details"]
    check(all(argv.count(x)==1 for x in flags),"switches")
    mtp=json.loads(one("--speculative-config"))
    graph=json.loads(one("--compilation-config"))
    check(mtp==dict(method="qwen3_5_mtp",num_speculative_tokens=1)
          and graph==dict(mode=3,cudagraph_mode="FULL_DECODE_ONLY",
                          cudagraph_capture_sizes=[2,4,8,16,24,32,48,64],pass_config=dict(enable_sp=False)),
          "MTP or graph mismatch")
    check(one("--port").isdigit() and 0<int(one("--port"))<65536,"port")
    template=argv.copy()
    template[template.index("--port")+1]="{port}"
    return dict(max_model_len=1024*k+512,max_num_seqs=32,max_num_batched_tokens=8064,
                enforce_eager=False,async_scheduling=False,prefix_caching=True,mamba_cache_mode="align",
                mamba_ssm_dtype="float32",kv_cache_dtype="auto",gpu_memory_utilization=.94,
                chunked_prefill=True,language_model_only=True,served_model_name="qwen38-27b",
                hccl_deterministic=True,cpu_weight_offload=False,compilation=graph,
                speculative=mtp,argv_template=template)

def identity(t,weights,stamp):
    legacy=t.wire.verify_ref(read(t.h.LEGACY)["runtime_identity"])
    check(digest(legacy)==LEGACY,"previous identity")
    old=t.wire.runtime_identity(legacy)
    check(old["common_server"]["enforce_eager"] is True,"review old eager identity")
    stack=old["stack"]
    model=Path(t.original[3])
    check(stack["image_digest"]==IMAGE and stack["vllm"]=="0.30.0+empty"
          and stack["vllm_ascend"]=="0.30.0","stack")
    for j,key in enumerate(("runtime_launcher","console_entrypoint")):
        check(t.wire.verify_ref(stack[key])==Path(t.old["argv"][j]),"runtime")
    check(digest(weights)==stamp and read(weights)==weights160.audit(
        model,t.wire.verify_ref(old["weights_manifest"]),False),"changed after hashing")
    cmd=(t.cap.command(t.h,t.original,1,8064) if t.k==64 else
         t.h.command(t.original,1,8064,"FULL_DECODE_ONLY"))
    a=t.d.parent/score.A[t.k]/"native/ENTRY_PLAN.json"
    check(digest(a)==(score.deploy.A if t.k==32 else score.deploy.s.A),"native entry")
    native=read(a)
    check(native["arm"]=="A" and native["plugins"]==t.h.BASE and not native.get("plugin_env")
          and t.env["HCCL_DETERMINISTIC"]=="true" and native["base_env_sha"]==score.q.sha_env(t.env)
          and not (set(t.env)&{"PYTHONPATH","Q38_WEAVE_MODE","Q38_WEAVE_DIR"}),"common environment")
    common=profile(cmd,t.k)
    check(common==profile(native["argv"],t.k)==profile(t.old["argv"],t.k) and
          Path(cmd[3])==model,"changed argv")
    check(t.wire.MODEL=="Qwen/Qwen3.8-27B" and t.wire.REVISION=="6e218df9","model")
    return dict(schema="qwen38.c32.runtime-identity/v1",model_id=t.wire.MODEL,revision=t.wire.REVISION,
                dtype="bfloat16",tensor_parallel=4,physical_npu=[2,3,4,5],profiler=False,
                weights_manifest=old["weights_manifest"],weight_check=t.wire.ref3(weights),
                stack=stack,common_server=common,base_env_sha=score.q.sha_env(t.env),
                config=t.h.PINS["config"],tokenizer=t.h.PINS["tokenizer"])

def input_path(t):
    return t.d/"natural-q64.QArrOr70/private/frozen.json" if t.k==64 else t.h.EXEC/"qwen38-c32-frozen-tokens.json"

def input_binding(t):
    path=input_path(t)
    check(digest(path)==(t.cap.Q64 if t.k==64 else t.h.PINS["prompts"]),"input hash")
    packet=read(path)
    if t.k==32:
        t.wire.validate_input(path)
    check(packet["warmup"]+packet["requests"]==t.prompts and len(t.prompts)==34 and
          len(packet["warmup"])==2 and t.h.KEYS==[
              "warmup-00","warmup-01",*[f"request-{i:02d}" for i in range(32)]],"order")
    prefix=packet["prefix_tokens"]
    check(prefix==(16384 if t.k==32 else 19) and t.wire.INPUT==t.v.INPUT==t.k*1024,"geometry")
    bodies=[]
    for prompt in t.prompts:
        body=t.wire.request_body(t.h.ALIAS,prompt)
        check(len(prompt)==1024*t.k and body==dict(model=t.h.ALIAS,prompt=prompt,temperature=0,
              top_p=1,seed=0,n=1,min_tokens=512,max_tokens=512,ignore_eos=True,stream=True,
              return_token_ids=True,stream_options=dict(include_usage=True)),"body")
        bodies.append(tag(body))
    check(len(set(bodies))==34,"repeated input")
    return dict(inputs=t.wire.ref3(path),request_hashes=bodies,prefix=prefix,input_tokens=t.k*1024,
                output_tokens=512,offered_concurrency=32,warmups=2,measured=32,release="one barrier",
                client=t.wire.ref3(Path(t.wire.__file__)),verifier=t.wire.ref3(Path(t.v.__file__)),
                sse_line_max=t.wire.SSE_LINE_MAX,sse_file_max=t.wire.SSE_FILE_MAX)

def wheel(t):
    return t.package/f"wheels/q38_weave-0.1-{t.k}-py3-none-any.whl"

def slot(t,common,i,arm):
    check(i in (1,2,3) and arm in ("A","B"),"slot")
    add=score.deploy.additions(t,PurePosixPath("{owner}/candidate")) if arm=="B" else {}
    return dict(profile=t.k,round=i,arm=arm,common=common,key=f"q{t.k}-r{i}-{arm.lower()}",
                plugin_env=add,wheel=t.wire.ref3(wheel(t)) if add else None,
                plugins=t.old["plugin_hashes"] if add else {})

def validate(t,slots,common):
    check(len(slots)==6,"three pairs")
    for j,rec in enumerate(slots):
        check(rec==slot(t,common,1+j//2,"AB"[j%2]),"changed round")
        env=rec["plugin_env"]
        if rec["arm"]=="A":
            check(not env and not rec["plugins"] and rec["wheel"] is None,"stock")
        else:
            check(env==dict(PYTHONPATH="{owner}/candidate/site",Q38_WEAVE_DIR="{owner}/candidate/q38_weave",
                    Q38_WEAVE_MODE="measure",VLLM_PLUGINS=t.h.BASE+",q38_weave")
                  and rec["wheel"]["sha256"]==score.WHEELS[t.k]
                  and set(rec["plugins"])==score.release.MODULES,"plugin")

def create(t,weights,stamp):
    data=identity(t,weights,stamp)
    wire=input_binding(t)
    common=tag([data,wire])
    slots=[slot(t,common,i,a) for i in (1,2,3) for a in "AB"]
    validate(t,slots,common)
    return dict(schema="q38.paired.plan/v1",runtime=data,request=wire,slots=slots,common=common,
                preflight_only=True,formal_pairs=0,eligible=False)

def save(path,data):
    with path.open("x") as f:
        json.dump(data,f,sort_keys=True,allow_nan=False)
        f.write("\n")

if __name__=="__main__":
    d,k,weights,stamp,output=sys.argv[1:]
    os.umask(0o077)
    t=score.context(Path(d).resolve(strict=True),int(k))
    plan=create(t,Path(weights),stamp)
    out=Path(output)
    out.mkdir(mode=0o700)
    save(out/"runtime.json",plan["runtime"])
    check(t.wire.runtime_identity(out/"runtime.json")==plan["runtime"],"wire identity")
    save(out/"plan.json",plan)
    print(json.dumps(dict(profile=t.k,plan=digest(out/"plan.json"),identity=digest(out/"runtime.json"),
               common=plan["common"],request=tag(plan["request"]),wheel=score.WHEELS[t.k],slots=6,
               formal_pairs=0,eligible=False)))

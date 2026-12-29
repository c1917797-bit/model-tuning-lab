"""Native vLLM batch canary. One process and one MAIN admission per model."""
import argparse
import ctypes as ct
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from switch_trial import digest, require, script_id
from switch_planner import search, transfer

BATCHES = [2, 4, 8]
NUMBERS = (3, 5, 7, 9, 11, 12, 14, 17)
ARM = dict(dtype="bfloat16", tensor_parallel_size=4, max_model_len=1024, max_num_seqs=8,
           max_num_batched_tokens=1024, enforce_eager=True, enable_prefix_caching=False,
           gpu_memory_utilization=.8, seed=0, trust_remote_code=False,
           distributed_executor_backend="mp", language_model_only=True,
           async_scheduling=False, mamba_ssm_cache_dtype="float32",
           additional_config={"enable_cpu_binding": False})
FILES = ("switch_engine.py", "switch_trial.py", "switch_projection.py", "switch_planner.py")


def physical_map():
    root = Path(os.environ["QWEN_RUN_EVIDENCE"])
    table = (root/"npu-before.txt").read_text()
    require(all(f"No running processes found in NPU {i} " in table for i in range(2, 6)),
            "no verified idle TP4 owner")
    acl = ct.CDLL("libascendcl.so")
    require(acl.aclInit(None) == 0, "ACL initialization")
    try:
        n = ct.c_uint32()
        require(acl.aclrtGetDeviceCount(ct.byref(n)) == 0 and n.value == 4, "device count")
        physical = []
        for i in range(4):
            card = ct.c_int32(-1)
            require(acl.aclrtGetPhyDevIdByLogicDevId(i, ct.byref(card)) == 0, "ACL mapping")
            physical.append(card.value)
        require(physical == [2, 3, 4, 5], "foreign device")
        return physical
    finally:
        acl.aclFinalize()


def workers():
    table = subprocess.check_output(["npu-smi", "info"], timeout=20, text=True)
    records = {}
    for card, pid in re.findall(r"(?m)^\|\s*([2-5])\s+0\s*\|\s*(\d+)\s*\|", table):
        p = int(pid)
        while p > 1 and p != os.getpid():
            p = int(Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()[1])
        require(p == os.getpid(), "foreign process or pid drift")
        if int(pid) != p:
            records.setdefault(card, []).append(int(pid))
    require(set(records) == set("2345"), "missing TP4 worker")
    return {k: sorted(v) for k, v in records.items()}


def generate(engine, prompts, params, width):
    start = time.perf_counter()
    answers = []
    for i in range(0, len(prompts), width):
        answers.extend(engine.generate(prompts[i:i+width], params, use_tqdm=False))
    elapsed = time.perf_counter() - start
    require(len(answers) == len(NUMBERS), "missing generations")
    out = [item.outputs[0] for item in answers]
    tokens = [list(item.token_ids) for item in out]
    return dict(seconds=elapsed, ids=digest(tokens), tokens=sum(map(len, tokens)),
                prompt_ids=digest([list(item.prompt_token_ids) for item in answers]),
                correct=sum(item.text.strip() == str(2*n) and item.finish_reason == "stop"
                            for item, n in zip(out, NUMBERS)))


def points(arm):
    values = arm["samples"]
    base, test = ([p[str(w)]["seconds"] for p in values] for w in (1, arm["width"]))
    return [statistics.median(base)/statistics.median(test)-1, max(base)/max(test)-1]


def select(source, seen):
    keys = [a["width"] for a in source["arms"] if a["accepted"]]
    require(len(keys) >= 2, "insufficient correct source candidates")
    left = [k for k in keys if k not in [s["width"] for s in seen]]
    require(bool(left), "pool exhausted")
    if len(left) == 1:
        return left[0]
    training = [a for a in source["arms"] if a["accepted"]] + seen
    x = [[math.log2(a["width"]), int(i >= len(keys))] for i, a in enumerate(training)]
    ranking = search(x, [points(a) for a in training], [[math.log2(w), 1] for w in left])
    # This canary permits exactly two target trials. There is no continuation
    # after choosing the second width. Apply the same rule during validation.
    if seen:
        return left[max(ranking, key=lambda score: score["one"])["index"]]
    return left[ranking[0]["index"]]


def validate(plan, report, source=None):
    side = "source" if source is None else "target"
    require(report["plan_sha256"] == digest(plan) and report["model"] == plan[side]
            and report["side"] == side and report["physical"] == [2,3,4,5]
            and report["versions"]["vllm"].startswith("0.30.0")
            and report["versions"]["vllm_ascend"] == "0.30.0"
            and report["workers"] == report["after"] and set(report["workers"]) == set("2345")
            and report["options"] == ARM, "wrong execution identity")
    if source is not None:
        validate(plan, source)
        require(report["versions"] == source["versions"] and source["complete"]
                and report["start_ns"] > source["end_ns"], "wrong transfer pair")
    previous = []
    for i, arm in enumerate(report["arms"]):
        width = BATCHES[i] if source is None else select(source, previous)
        require(arm["width"] == width and len(arm["samples"]) == 4, "wrong arm")
        for j, pair in enumerate(arm["samples"]):
            require(list(pair) == (["1", str(width)] if j % 2 == 0 else [str(width), "1"]),
                    "wrong order")
            require(all(math.isfinite(v["seconds"]) and v["seconds"] > 0 and v["tokens"] > 0
                        for v in pair.values()), "invalid measurements")
        require(arm["accepted"] == accepted(arm), "incorrect output gate")
        previous.append(arm)
        if not arm["accepted"]:
            break
    require(len(previous) == len(report["arms"]) and bool(previous) and
            report["complete"] == (len(previous) == (3 if source is None else 2)
                                   and all(a["accepted"] for a in previous)), "partial report")
    return previous


def accepted(arm):
    outputs = [*arm["warmup"], *(v for pair in arm["samples"] for v in pair.values())]
    return (len(outputs) == 10 and all(o["correct"] == 8 for o in outputs)
            and len({(o["prompt_ids"], o["ids"], o["tokens"]) for o in outputs}) == 1)


def experiment(plan, root, source, out):
    side = "source" if source is None else "target"
    require(plan["mode"] == "engine" and plan["scripts"] == {p: script_id(p) for p in FILES},
            "engine plan mismatch")
    if source is not None:
        validate(plan, source)
        require(source["complete"], "source quality gate")
    for filename, key in [("config.json","config_sha256"), ("model.safetensors.index.json","index_sha256"),
                          ("tokenizer.json","tokenizer_sha256")]:
        require(hashlib.sha256((root/filename).read_bytes()).hexdigest() == plan[side][key],
                "different checkpoint or tokenizer")
    report = dict(side=side, start_ns=time.time_ns(), plan_sha256=digest(plan), model=plan[side],
                  options=ARM, physical=physical_map(), arms=[], complete=False,
                  versions={k: version(k) for k in ("vllm", "vllm_ascend", "torch", "torch_npu")})
    from vllm import LLM, SamplingParams
    start = time.perf_counter()
    engine = LLM(model=str(root), **ARM)
    report["load_seconds"] = time.perf_counter()-start
    tokenizer = engine.get_tokenizer()
    prompts = [tokenizer.apply_chat_template(
        [{"role":"user", "content":f"What is 2 times {n}? Reply with only the integer."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for n in NUMBERS]
    params = SamplingParams(temperature=0, seed=0, max_tokens=16)
    report["workers"] = workers()
    for i in range(3 if source is None else 2):
        width = BATCHES[i] if source is None else select(source, report["arms"])
        def call(w):
            return generate(engine, prompts, params, w)
        warmup = [call(1), call(width)]
        samples = [{str(w): call(w) for w in ((1, width) if j%2 == 0 else (width, 1))}
                   for j in range(4)]
        arm = dict(width=width, warmup=warmup, samples=samples)
        arm["accepted"] = accepted(arm)
        report["arms"].append(arm)
        if not arm["accepted"]:
            break
        if source is not None:
            base = next(a for a in source["arms"] if a["width"] == width)
            arm["migration"] = transfer([([1], points(base)[0])], [1], [points(arm)[0]], .1, 0)
    report.update(after=workers(), end_ns=time.time_ns(),
                  complete=all(a["accepted"] for a in report["arms"]))
    validate(plan, report, source)
    with out.open("x") as f:
        json.dump(report, f, allow_nan=False)
    print("SWITCH_RESULT", side, report["complete"], digest(report), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--source", type=Path)
    opt = cli.parse_args()
    experiment(json.loads(opt.plan.read_text()), opt.model,
               json.loads(opt.source.read_text()) if opt.source else None, opt.out)

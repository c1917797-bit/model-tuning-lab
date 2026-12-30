"""Read the extracted Ascend image with the standard library only. Never import its code."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

# These are image combinations, not versions inferred from the host or a model name.
PAIRS = {
    "0.23.0": ("3.12.13", "9.1.0", "2.10.0.post4", "5.5.4"),
    "0.30.0": ("3.12.16", "9.2.1", "2.10.0.post7", "5.14.1"),
}
FIELDS = """model tokenizer trust_remote_code dtype tensor_parallel_size pipeline_parallel_size
data_parallel_size distributed_executor_backend max_model_len max_num_batched_tokens
max_num_seqs enforce_eager enable_prefix_caching enable_chunked_prefill long_prefill_token_threshold
kv_cache_memory_bytes speculative_config async_scheduling language_model_only disable_log_stats
generation_config""".split()

# The source scan and the private inventory reader must agree on every required API.
SIGNATURES = {
    "engine": (
        "LLMEngine",
        dict(
            from_engine_args="engine_args",
            collective_rpc="method timeout args",
            add_request="request_id prompt params",
            step="",
            abort_request="request_ids",
            get_tokenizer="",
            has_unfinished_requests="",
            reset_prefix_cache="",
        ),
    ),
    "client": ("InprocClient", dict(shutdown="timeout")),
    "worker": ("NPUWorker", dict(execute_model="scheduler_output", sample_tokens="grammar_output")),
    "runner": (
        "NPUModelRunner",
        dict(execute_model="scheduler_output", sample_tokens="grammar_output"),
    ),
    "profiler": (
        None,
        dict(tensorboard_trace_handler="dir_name worker_name analyse_flag async_mode"),
    ),
    "groups": (None, dict(get_tp_group="", get_dp_group="", get_pp_group="", get_world_group="")),
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def require_signatures(functions):
    """Keep optional source parameters while rejecting absent or malformed declarations."""
    required = {
        key + "." + name: args.split()
        for key, (_, methods) in SIGNATURES.items()
        for name, args in methods.items()
    }
    need(
        type(functions) is dict and functions.keys() == required.keys(),
        "incomplete image signatures",
    )
    for name, args in required.items():
        names = functions[name]
        need(
            type(names) is list
            and all(type(n) is str and n.isidentifier() for n in names)
            and len(names) == len(set(names))
            and set(args) <= set(names),
            "image signature changed for " + name,
        )


def one(seq):
    found = list(seq)
    need(len(found) == 1, "missing or ambiguous image component")
    return found[0]


def paths(root):
    root = Path(root).resolve(strict=True)
    workspace = root / "vllm-workspace"
    core = workspace / "vllm/vllm"
    npu = workspace / "vllm-ascend/vllm_ascend/worker"
    packages = one(root.glob("usr/local/python*/lib/python*/site-packages"))
    return packages, dict(
        engine=core / "v1/engine/llm_engine.py",
        client=core / "v1/engine/core_client.py",
        args=core / "engine/arg_utils.py",
        scheduler=core / "config/scheduler.py",
        input=core / "v1/engine/input_processor.py",
        groups=core / "distributed/parallel_state.py",
        worker=npu / "worker.py",
        runner=npu / "model_runner_v1.py",
        profiler=packages / "torch_npu/profiler/profiler.py",
    )


def runtime_paths(root, release):
    """Bind the 0.30.0 scheduling and output implementations separately from their APIs."""
    need(release in PAIRS, "unreviewed runtime sources")
    if release != "0.30.0":
        return {}
    core = Path(root).resolve(strict=True) / "vllm-workspace/vllm/vllm"
    return dict(
        v1_core=core / "v1/engine/core.py",
        v1_scheduler=core / "v1/core/sched/scheduler.py",
        v1_scheduler_output=core / "v1/core/sched/output.py",
        v1_output_processor=core / "v1/engine/output_processor.py",
        cache=core / "config/cache.py",
        compilation=core / "config/compilation.py",
        vllm_config=core / "config/vllm.py",
    )


def inspect_image(root):
    root = Path(root).resolve(strict=True)
    packages, files = paths(root)
    versions = {}
    for package in ("vllm", "vllm_ascend", "torch", "torch_npu", "transformers"):
        path = one(packages.glob(package + "-*.dist-info/METADATA"))
        need(path.resolve().is_relative_to(root), "metadata outside image")
        meta = path.read_text(encoding="utf-8")
        name, version = [
            one(re.findall("^" + k + ": (.+)$", meta, re.M)) for k in ("Name", "Version")
        ]
        need(name.lower().replace("-", "_") == package, "incorrect distribution")
        versions[package] = version.strip()
    release = versions["vllm_ascend"]
    need(release in PAIRS and versions["vllm"] == release + "+empty", "unreviewed vLLM pair")
    py, cann, torch_npu, transformers = PAIRS[release]
    need(
        packages.parents[2].name == "python" + py
        and (root / "usr/local/Ascend" / ("cann-" + cann)).is_dir()
        and versions["torch"] == "2.10.0+cpu"
        and versions["torch_npu"] == torch_npu
        and versions["transformers"] == transformers,
        "image stack mismatch",
    )
    versions.update(python=py, cann=cann)
    trees, sources, functions = {}, {}, {}
    for key, file in files.items():
        need(file.resolve().is_relative_to(root), "source outside image")
        raw = file.read_bytes()
        trees[key] = ast.parse(raw)
        sources[key] = hashlib.sha256(raw).hexdigest()

    # Match the exact reviewed bytes. These modules have no signature check
    # and may use a newer Python grammar than the offline inventory reader.
    for key, file in runtime_paths(root, release).items():
        need(
            file.resolve().is_relative_to(root) and file.is_file(), "invalid runtime source " + key
        )
        sources[key] = hashlib.sha256(file.read_bytes()).hexdigest()

    def body(key, cls):
        nodes = trees[key].body
        if cls:
            nodes = one(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls).body
        return nodes

    for key, (cls, methods) in SIGNATURES.items():
        nodes = body(key, cls)
        for name in methods:
            n = one(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
            names = [a.arg for a in n.args.args + n.args.kwonlyargs]
            functions[key + "." + name] = names
    require_signatures(functions)

    def fields(key, cls):
        return {n.target.id for n in body(key, cls) if isinstance(n, ast.AnnAssign)}

    need(set(FIELDS) <= fields("args", "EngineArgs"), "missing launch options")
    need(
        {"async_scheduling", "enable_chunked_prefill", "long_prefill_token_threshold"}
        <= fields("scheduler", "SchedulerConfig"),
        "unsupported scheduler",
    )
    return dict(
        schema="switch-ascend-image/v1",
        versions=versions,
        sources=sources,
        signatures=functions,
        worker_pins={k: sources[k] for k in ("worker", "runner")},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(json.dumps(inspect_image(cli.parse_args().root), sort_keys=True))

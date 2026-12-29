"""Pinned CPU Qwen3Next RMSNormGated contract and deterministic source generator."""

import ast
import hashlib
import re
from pathlib import Path

from switch_trial import digest, require

KIND = "rms_norm_gated"
OWNER = "Qwen3NextRMSNormGated"
MODULE = "transformers.models.qwen3_next.modeling_qwen3_next"
SOURCE = "ce8dd330895e7b589a773e3aa1574f3f6b1749ad052d0b55efc94a0dc8502dd4"
VERSION = "4.57.6"
TEMPLATES = Path(__file__).with_name("switch_norm_templates")


def pattern():
    return ["mul", ["rms_norm_weight", "$hidden_states"], ["silu", "$gate"]]


def check_site(text, line):
    """Only the unfused class in the reviewed local transformers revision."""
    require(
        isinstance(text, str)
        and hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest() == SOURCE
        and type(line) is int
        and line == 81,
        "unreviewed RMSNormGated source or site",
    )
    cls = next(node for node in ast.parse(text).body if getattr(node, "name", "") == OWNER)
    forward = next(node for node in cls.body if getattr(node, "name", "") == "forward")
    stmt = forward.body[-2]
    require(
        stmt.lineno == line
        and isinstance(stmt.value, ast.BinOp)
        and isinstance(stmt.value.op, ast.Mult)
        and ast.unparse(stmt.value.right) == "F.silu(gate.to(torch.float32))",
        "wrong RMSNormGated multiplication",
    )


def geometry(shape, dtype, eps):
    require(
        type(shape) is list
        and len(shape) == 2
        and all(type(n) is int for n in shape)
        and 1 <= shape[0] <= 4096
        and shape[1] == 128
        and dtype in ("float32", "bfloat16")
        and type(eps) is float
        and eps == 1e-6,
        "unsupported RMSNormGated shape, dtype or epsilon",
    )


def graph(text, config, config_id, inputs, dtype):
    check_site(text, 81)
    require(
        config_id
        and set(inputs) == {"hidden_states", "gate"}
        and type(config.get("linear_value_head_dim")) is int
        and config.get("linear_value_head_dim") == 128,
        "need the reviewed linear value head and gate",
    )
    eps = config.get("rms_norm_eps")
    shape = inputs["hidden_states"]
    geometry(shape, dtype, eps)
    geometry(inputs["gate"], dtype, eps)
    require(inputs["gate"] == shape, "gate shape mismatch")
    nodes = [
        dict(
            id="n0",
            op="rms_norm_weight",
            inputs=["$hidden_states"],
            shape=shape,
            line=80,
            weight="self.weight",
            weight_shape=[128],
            eps=eps,
            reduction_dtype="float32",
        ),
        dict(id="n1", op="silu", inputs=["$gate"], shape=shape, line=81, compute_dtype="float32"),
        dict(id="n2", op="mul", inputs=["n0", "n1"], shape=shape, line=81, cast_to=dtype),
    ]
    result = dict(
        source_sha256=SOURCE,
        config_sha256=config_id,
        class_name=OWNER,
        inputs=inputs,
        dtype=dtype,
        output="n2",
        nodes=nodes,
    )
    return dict(result, graph_sha256=digest(result))


def render(task):
    from switch_codegen import _json, _sha

    require(
        set(task) == {"kind", "node", "shape", "dtype", "graph_sha256", "source_sha256", "eps"}
        and task["kind"] == KIND
        and task["node"] == "n2"
        and task["source_sha256"] == SOURCE
        and isinstance(task["graph_sha256"], str)
        and re.fullmatch("[0-9a-f]{64}", task["graph_sha256"])
        and task["graph_sha256"] != "0" * 64,
        "invalid reviewed RMSNormGated task",
    )
    shape, dtype, eps = task["shape"], task["dtype"], task["eps"]
    geometry(shape, dtype, eps)
    key = digest(task)[:16]
    namespace = "mst_gnorm_" + key
    files = {}
    cases = [
        dict(case_id=key + "-" + str(i), shape=[n, 128], dtype=dtype)
        for i, n in enumerate(dict.fromkeys([shape[0], 1, 3]))
    ]
    for name in ("adapter.py", "check_cpu.py"):
        source = (TEMPLATES / (name + ".in")).read_text(encoding="utf-8-sig")
        for token, value in dict(
            SHAPE=repr(tuple(shape)),
            DTYPE=dtype,
            NAMESPACE=namespace,
            EPS=repr(eps),
            CASES=repr(cases),
        ).items():
            source = source.replace("@" + token + "@", value)
        compile(source, name, "exec", dont_inherit=True)
        files[name] = source.encode()
    files["cases.json"] = _json(
        dict(
            operator="mst_rms_norm_gated",
            cases=cases,
            eps=eps,
            oracle="unfused_fp32_rms_weight_then_fp32_silu",
        )
    )
    files["manifest.json"] = _json(
        dict(
            schema="switch-gated-norm-source/v1",
            task=task,
            namespace=namespace,
            files={name: _sha(data) for name, data in files.items()},
            status="partial-component",
            enabled_by_default=False,
            backend="cpu",
            device_compiled=False,
            deployment_permitted=False,
        )
    )
    return files

"""Reversible torch.fx replacement for a caller-owned trusted CPU instance."""

from contextlib import contextmanager
import json
import operator
from pathlib import Path

import torch

import switch_codegen
from switch_graph import _read, analyze
from switch_trial import digest, require


FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "switch_graph"
PIN = "7fee3d8b95d69c9afbff3d05d97f12cd3766a2ff29cbaf5388fb5a1bb9dda524"


class _CpuGate(torch.nn.Module):
    def __init__(self, handle):
        super().__init__()
        self.handle = handle

    def forward(self, gate, up):
        require(gate.device.type == up.device.type == "cpu", "CPU fixture only")
        return self.handle(gate, up)


def _bind(trace, report):
    """Map AST IDs to the actual FX operations, checking the directed edges."""
    bound, order = {}, iter(report["nodes"])
    shapes = {"$" + k: v for k, v in report["inputs"].items()}
    for node in trace.graph.nodes:
        if node.op == "placeholder":
            require(node.target in report["inputs"], "unbound FX argument")
            bound[node] = "$" + node.target
            continue
        args = [bound[edge] for edge in node.args]
        if node.op == "output":
            require(args == [report["output"]], "different return node")
            continue
        shape = shapes[args[0]]
        if node.op == "call_module" and type(trace.get_submodule(node.target)) is torch.nn.Linear:
            linear = trace.get_submodule(node.target)
            require(
                linear.in_features == shape[-1]
                and linear.bias is None
                and list(linear.weight.shape) == [linear.out_features, linear.in_features],
                "projection module mismatch",
            )
            shape = shape[:-1] + [linear.out_features]
            op = "linear:" + node.target
        elif node.op == "call_module" and type(trace.get_submodule(node.target)) is torch.nn.SiLU:
            require(not trace.get_submodule(node.target).inplace, "in-place activation")
            op = "silu"
        elif node.op == "call_function" and node.target is torch.nn.functional.silu:
            require(node.kwargs.get("inplace", False) is False, "in-place activation")
            op = "silu"
        elif node.op == "call_function" and node.target in (operator.mul, operator.add):
            require(shapes[args[1]] == shape, "FX broadcasting")
            op = "mul" if node.target is operator.mul else "add"
        else:
            raise ValueError("unapproved FX operation")
        spec = next(order, None)
        require(
            spec and spec["op"] == op and args == spec["inputs"] and shape == spec["shape"],
            "FX region drift",
        )
        bound[node] = spec["id"]
        shapes[spec["id"]] = shape
    require(next(order, None) is None, "missing FX node")
    return {name: node for node, name in bound.items()}


@contextmanager
def _rewrite(model, report, task, handle):
    require("forward" not in vars(model), "unexpected existing override")
    trace = torch.fx.symbolic_trace(model)
    target = _bind(trace, report)[task["node"]]
    act, up = target.args
    require(
        target.target is operator.mul
        and (
            act.target is torch.nn.functional.silu
            or (act.op == "call_module" and type(trace.get_submodule(act.target)) is torch.nn.SiLU)
        )
        and set(act.users) == {target},
        "wrong or shared activation",
    )
    if act.op == "call_module":
        activation = trace.get_submodule(act.target)
        require(
            not activation._forward_pre_hooks
            and not activation._forward_hooks
            and "forward" not in vars(activation),
            "activation has hooks or an override",
        )
    name = "selected_gate"
    while hasattr(trace, name):
        name += "_"
    trace.add_module(name, _CpuGate(handle))
    with trace.graph.inserting_before(target):
        fused = trace.graph.call_module(name, args=(act.args[0], up))
    target.replace_all_uses_with(fused)
    trace.graph.erase_node(target)
    trace.graph.erase_node(act)
    trace.graph.lint()
    trace.recompile()
    # Instance-local override. No production model or class-level assignment.
    model.forward = trace.forward
    try:
        yield
    finally:
        del model.forward


@contextmanager
def applied(model, report, package):
    """Temporarily apply one selected gate to an already trusted CPU eval model.

    FX evaluates Python to trace the instance. Never pass an untrusted model.
    No path, class or checkpoint from a report is imported or instantiated.
    The caller must exclusively own the instance until context exit.
    """
    require(
        isinstance(model, torch.nn.Module) and not any(m.training for m in model.modules()),
        "trusted eval instance required",
    )
    require(
        type(model).__name__ == report["class_name"] and "forward" not in vars(model),
        "wrong model class or existing override",
    )
    filename = type(model).forward.__code__.co_filename
    require(_read(filename)[1] == report["source_sha256"], "forward source mismatch")
    identity = {
        k: report[k]
        for k in (
            "source_sha256",
            "config_sha256",
            "class_name",
            "inputs",
            "dtype",
            "output",
            "nodes",
        )
    }
    require(digest(identity) == report["graph_sha256"], "graph digest mismatch")
    files = switch_codegen._checked(package)
    task = json.loads(files["manifest.json"])["task"]
    selected = report["plan"]["selected"] if report["plan"] else []
    tasks = report["framework_tasks"]
    require(
        len(selected) == len(set(selected)) == len(tasks)
        and set(selected) == {item["id"] for item in tasks}
        and all(
            item["id"] in report["matches"]
            and all(item[k] == v for k, v in report["matches"][item["id"]].items())
            for item in tasks
        )
        and sorted(n for item in tasks for n in item["nodes"])
        == sorted(node["id"] for node in report["nodes"]),
        "incomplete or inconsistent selection",
    )
    require(
        task in report["generation_tasks"]
        and task["graph_sha256"] == report["graph_sha256"]
        and task["dtype"] == report["dtype"]
        and any(
            item["id"] in selected
            and item["output"] == task["node"]
            and item["mode"] == "new"
            and item["implementation"] == "silu_mul"
            for item in report["framework_tasks"]
        ),
        "package does not implement the chosen region",
    )
    require(
        any(n["id"] == task["node"] and n["shape"] == task["shape"] for n in report["nodes"]),
        "task shape mismatch",
    )
    dtype = getattr(torch, task["dtype"])
    require(
        all(
            t.device.type == "cpu" and t.dtype == dtype
            for t in (*model.parameters(), *model.buffers())
        ),
        "CPU dtype mismatch",
    )
    with torch.no_grad(), switch_codegen.registered(package, enabled=True) as handle:
        with _rewrite(model, report, task, handle):
            yield handle.stats


def verify_rewrite(report, package):
    """Bind the chosen AST region to generated code and test full block rollback."""
    path = FIXTURE / "modeling.py"
    expected = analyze(path, FIXTURE / "catalog.json")
    require(
        expected["source_sha256"] == PIN and expected == report,
        "only the pinned fixture and its exact selection may execute",
    )
    (task,) = expected["generation_tasks"]
    with torch.random.fork_rng(devices=[]), torch.no_grad(), torch.device("cpu"):
        torch.random.default_generator.manual_seed(41)
        # Execute exactly the pinned bytes. Do not reopen a path after checking
        # its digest or let an adjacent bytecode cache supply a different class.
        source, identity = _read(path)
        require(identity == PIN, "fixture changed")
        trusted = {"__name__": "switch_fixture"}
        exec(compile(source, str(path), "exec"), trusted)
        model = trusted["GatedBlock"]().float().eval()
        original = model.forward
        cases = [
            torch.randn(16, 8, device="cpu", dtype=torch.float32) * scale for scale in (0.125, 1, 3)
        ]
        tail = cases[0][:7].clone()
        reference = [model(x) for x in cases]
        tail_ref = model(tail)
        with applied(model, expected, package) as stats:
            samples = [model(x) for x in cases]
            for actual, ref in zip(samples, reference):
                torch.testing.assert_close(actual, ref, rtol=2e-6, atol=2e-6)
            require(torch.equal(tail_ref, model(tail)), "off-shape fallback changed output")
            require(
                stats == {"cpu": len(cases), "npu": 0, "fallback": 1},
                "generated operator not activated",
            )
        require(
            model.forward == original
            and all(torch.equal(model(x), ref) for x, ref in zip(cases, reference)),
            "model rollback failed",
        )
    return dict(
        schema="switch-rewrite/v1",
        scope="pinned_cpu_gated_block",
        activated=True,
        rollback=True,
        node=task["node"],
        graph_sha256=task["graph_sha256"],
        dispatch=dict(stats),
        torch=str(torch.__version__),
        rtol=2e-6,
        atol=2e-6,
        max_abs=max((x - y).abs().max().item() for x, y in zip(samples, reference)),
        deployment_permitted=False,
    )

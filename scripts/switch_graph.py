"""Static forward extraction and priced, single-output subgraph matching.

Never import or execute the inspected model. This plans a bounded branch-free
region with explicit shapes. It makes no claim about installed kernel behavior.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

from switch_arch import _cost
from switch_codegen import supports_silu_mul_shape
from switch_planner import cover
from switch_trial import digest, require
import switch_gated_norm as gated_norm

gated_norm_pattern = gated_norm.pattern
check_rms_norm_gated_site = gated_norm.check_site


def _read(path):
    p = Path(path)
    require(p.is_file() and p.stat().st_size <= 4 * 1024**2, "invalid source size")
    data = p.read_bytes().replace(b"\r\n", b"\n")
    return data.decode("utf-8-sig"), hashlib.sha256(data).hexdigest()


def _one(items, name):
    found = [i for i in items if i.name == name]
    require(len(found) == 1, "expected one definition for " + name)
    return found[0]


def _path(expr):
    if isinstance(expr, ast.Name):
        return expr.id
    require(isinstance(expr, ast.Attribute), "dynamic lookup not supported")
    return _path(expr.value) + "." + expr.attr


def _size(x):
    require(type(x) is int and 0 < x <= 2**24, "invalid dimension")
    return x


def _bindings(tree):
    bindings = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for name in stmt.names:
                root = name.name.split(".")[0]
                bindings[name.asname or root] = name.name if name.asname else root
        elif isinstance(stmt, ast.ImportFrom):
            for name in stmt.names:
                # Relative imports can point to an unrelated package-local torch.
                module = "." * stmt.level + (stmt.module or "")
                bindings[name.asname or name.name] = module + "." + name.name
    # A reassignment could shadow an imported identifier.
    for stmt in tree.body:
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            bindings.pop(stmt.name, None)
        elif not isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for node in ast.walk(stmt):
                if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(
                    node.ctx, (ast.Store, ast.Del)
                ):
                    while isinstance(node, ast.Attribute):
                        node = node.value
                    if isinstance(node, ast.Name):
                        bindings.pop(node.id, None)
    return bindings


def _resolve(expr, bindings):
    name = _path(expr)
    root, _, rest = name.partition(".")
    return bindings.get(root, "?") + ("." + rest if rest else "")


def check_silu_mul_site(source, line):
    """Bind the label to a unique, statically resolved Python product without imports."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("invalid silu_mul source") from exc
    bindings = _bindings(tree)
    matches = []
    for expr in ast.walk(tree):
        if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Mult):
            continue
        call = expr.left
        if not isinstance(call, ast.Call) or len(call.args) != 1 or call.keywords:
            continue
        try:
            resolved = _resolve(call.func, bindings)
        except ValueError:
            continue  # Dynamic attribute access cannot establish this signature.
        if resolved == "torch.nn.functional.silu":
            matches.append(expr)
    require(len(matches) == 1 and matches[0].lineno == line, "missing or ambiguous silu_mul site")
    site = matches[0]
    root = _path(site.left.func).split(".")[0]
    # Keep the same branch-free boundary as inspect_forward. A nested function,
    # local binding or wildcard import could change the meaning of the alias.
    scopes = [tree] + [n for n in tree.body if isinstance(n, ast.ClassDef)]
    owners = [
        fn
        for scope in scopes
        for fn in scope.body
        if isinstance(fn, ast.FunctionDef)
        and any(
            isinstance(stmt, (ast.Assign, ast.Return))
            and stmt.value is not None
            and site in ast.walk(stmt.value)
            for stmt in fn.body
        )
    ]
    require(len(owners) == 1, "unsupported silu_mul scope")
    owner = owners[0]
    require(
        not owner.decorator_list
        and all(isinstance(s, (ast.Assign, ast.Return, ast.Expr)) for s in owner.body)
        and not any(isinstance(n, ast.alias) and n.name == "*" for n in ast.walk(tree)),
        "unverified silu_mul scope",
    )
    for node in ast.walk(owner):
        require(
            not isinstance(node, (ast.Lambda, ast.IfExp, ast.BoolOp, ast.comprehension)),
            "dynamic silu_mul scope",
        )
        if isinstance(node, ast.arg):
            require(node.arg != root, "shadowed silu_mul import")
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(
            node.ctx, (ast.Store, ast.Del)
        ):
            while isinstance(node, ast.Attribute):
                node = node.value
            require(not isinstance(node, ast.Name) or node.id != root, "shadowed silu_mul import")


def _modules(cls, bindings, config):
    """Resolve a small, explicit constructor vocabulary, including HF Qwen3MLP."""
    sizes, modules = {}, {}

    def dim(expr):
        if isinstance(expr, ast.Constant):
            return _size(expr.value)
        name = _path(expr)
        if name.startswith("config."):
            return _size(config.get(name[7:]))
        return _size(sizes.get(name))

    for fn in cls.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name != "__init__":
            continue
        require(not fn.decorator_list, "decorated constructor")
        require(
            not any(a.arg in bindings for a in ast.walk(fn.args) if isinstance(a, ast.arg)),
            "constructor shadows an imported identifier",
        )
        for stmt in fn.body:
            if isinstance(stmt, ast.Expr) and (
                isinstance(stmt.value, ast.Constant)
                or ast.unparse(stmt.value) == "super().__init__()"
            ):
                continue
            require(
                isinstance(stmt, ast.Assign) and len(stmt.targets) == 1,
                "unsupported constructor control flow",
            )
            name, expr = _path(stmt.targets[0]), stmt.value
            require(
                name.startswith("self.") and name not in modules and name not in sizes,
                "ambiguous module declaration",
            )
            if isinstance(expr, ast.Call) and _resolve(expr.func, bindings) == "torch.nn.Linear":
                require(
                    len(expr.args) == 2
                    and all(
                        kw.arg == "bias"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is False
                        for kw in expr.keywords
                    )
                    and expr.keywords,
                    "require explicit bias-free Linear shapes",
                )
                modules[name] = ("linear:" + name[5:], dim(expr.args[0]), dim(expr.args[1]))
            elif (
                isinstance(expr, ast.Subscript)
                and _resolve(expr.value, bindings)
                in ("...activations.ACT2FN", "transformers.activations.ACT2FN")
                and _path(expr.slice) == "config.hidden_act"
            ):
                require(config.get("hidden_act") == "silu", "unverified activation")
                modules[name] = ("silu", None, None)
            elif isinstance(expr, ast.Name) and expr.id == "config":
                continue
            else:
                sizes[name] = dim(expr)
    return modules


def inspect_forward(model_path, class_name, inputs, dtype, config_path=None):
    """Build a bounded DAG, preserving argument order, variable reuse and shape."""
    source, source_id = _read(model_path)
    tree = ast.parse(source)
    cls = _one((s for s in tree.body if isinstance(s, ast.ClassDef)), class_name)
    forward = _one((s for s in cls.body if isinstance(s, ast.FunctionDef)), "forward")
    require(
        not cls.decorator_list
        and not forward.decorator_list
        and sum(getattr(s, "name", "") == "__init__" for s in cls.body) <= 1,
        "ambiguous decorated or duplicate entry",
    )
    bindings = _bindings(tree)
    config, config_id = {}, None
    if config_path is not None:
        data, config_id = _read(config_path)
        cfg = json.loads(data)
        config = cfg.get("text_config", cfg)
    if class_name == gated_norm.OWNER:
        return gated_norm.graph(source, config, config_id, inputs, dtype)
    modules = _modules(cls, bindings, config)
    args = forward.args
    names = [a.arg for a in args.posonlyargs + args.args]
    require(
        inputs
        and names[:1] == ["self"]
        and set(names[1:]) == set(inputs)
        and not (args.vararg or args.kwarg or args.kwonlyargs or args.defaults)
        and not set(names).intersection(bindings),
        "unsupported forward signature",
    )
    require(dtype in ("float32", "float16", "bfloat16"), "unsupported dtype")
    variables = {name: "$" + name for name in inputs}
    shapes = {}
    for name, shape in inputs.items():
        require(isinstance(shape, list) and 1 <= len(shape) <= 4, "invalid input rank")
        shapes[variables[name]] = [_size(d) for d in shape]
    nodes = []

    def visit(expr):
        if isinstance(expr, ast.Name):
            require(expr.id in variables, "unbound reference")
            return variables[expr.id]
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Mult, ast.Add)):
            op = "mul" if isinstance(expr.op, ast.Mult) else "add"
            args = [visit(expr.left), visit(expr.right)]
            shape = shapes[args[0]]
            require(shape == shapes[args[1]], "broadcasting requires separate review")
        elif isinstance(expr, ast.Call):
            require(len(expr.args) == 1 and not expr.keywords, "unsupported call signature")
            args = [visit(expr.args[0])]
            shape = shapes[args[0]]
            if _resolve(expr.func, bindings) == "torch.nn.functional.silu":
                op = "silu"
            else:
                method = _path(expr.func)
                require(method in modules, "unresolved implementation: " + method)
                op, dim_in, dim_out = modules[method]
                if dim_in is not None:
                    require(shape[-1] == dim_in, "projection shape mismatch")
                    shape = shape[:-1] + [dim_out]
        else:
            raise ValueError("unsupported operation: " + type(expr).__name__)
        require(len(nodes) < 64, "split large forward into reviewed regions")
        key = "n" + str(len(nodes))
        shapes[key] = shape
        nodes.append(dict(id=key, op=op, inputs=args, shape=shape, line=expr.lineno))
        return key

    require(isinstance(forward.body[-1], ast.Return), "need one final return")
    for stmt in forward.body[:-1]:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        require(
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name),
            "unsupported statement or control flow",
        )
        target = stmt.targets[0].id
        require(target != "self" and target not in bindings, "shadowed binding")
        variables[target] = visit(stmt.value)
    output = visit(forward.body[-1].value)
    live = {output}
    for node in reversed(nodes):
        require(node["id"] in live, "unused operation requires manual review")
        live.update(node["inputs"])
    require(nodes, "empty graph")
    graph = dict(
        source_sha256=source_id,
        config_sha256=config_id,
        class_name=class_name,
        inputs=inputs,
        dtype=dtype,
        output=output,
        nodes=nodes,
    )
    return dict(graph, graph_sha256=digest(graph))


def _match(pattern, root, nodes, users):
    """Ordered tree embedding with explicit repeated input and single-exit checks."""
    bound, covered = {}, set()

    def match(expr, key):
        if isinstance(expr, str) and re.fullmatch(r"\$[a-zA-Z_]\w*", expr):
            if key in covered or (expr not in bound and key in bound.values()):
                return False
            return bound.setdefault(expr, key) == key
        require(isinstance(expr, list) and len(expr) >= 2, "invalid pattern")
        if key not in nodes or key in covered or key in bound.values():
            return False
        n = nodes[key]
        if n["op"] != expr[0] or len(n["inputs"]) != len(expr) - 1:
            return False
        covered.add(key)
        return all(match(arg, edge) for arg, edge in zip(expr[1:], n["inputs"]))

    if (
        match(pattern, root)
        and root in covered
        and all(users[n] <= covered for n in covered - {root})
    ):
        return dict(nodes=sorted(covered), inputs=bound, output=root)
    return None


def analyze(model_path, catalog, *, config_path=None):
    """Resolve reviewed patterns to concrete node IDs and select a priced partition."""
    if not isinstance(catalog, dict):
        catalog = json.loads(_read(catalog)[0])
    graph = inspect_forward(
        model_path, catalog["class_name"], catalog["inputs"], catalog["dtype"], config_path
    )
    require(
        catalog["source_sha256"] == graph["source_sha256"]
        and catalog["config_sha256"] == graph["config_sha256"]
        and catalog["reviewed"] is True
        and catalog["cost_unit"] == "hours"
        and catalog["evidence"].strip(),
        "catalog is unreviewed or stale",
    )
    nodes = {n["id"]: n for n in graph["nodes"]}
    users = {key: set() for key in nodes}
    for key, node in nodes.items():
        for edge in node["inputs"]:
            if edge in users:
                users[edge].add(key)
    matches, options, by_name, excluded = {}, {}, {}, {}
    for name, option in catalog["options"].items():
        require(
            re.fullmatch(r"[a-zA-Z0-9_-]+", name)
            and option["implementation"].strip()
            and option["mode"] in ("reuse", "adapt", "new"),
            "invalid implementation",
        )
        cost = _cost(option["cost"])
        by_name[name] = []
        for root, node in nodes.items():
            match = _match(option["pattern"], root, nodes, users)
            if match:
                key = name + "@" + root
                require(len(matches) < 128, "too many matches")
                matches[key] = dict(
                    match,
                    implementation=option["implementation"],
                    mode=option["mode"],
                    source_line=node["line"],
                )
                # Check each concrete site before expanding fees or exclusions.
                # An existing implementation can have a different capacity.
                if option["mode"] == "new" and option["implementation"] == "silu_mul":
                    exact = _match(["mul", ["silu", "$gate"], "$up"], root, nodes, users)
                    require(
                        exact and exact["nodes"] == match["nodes"], "generator boundary mismatch"
                    )
                    if not supports_silu_mul_shape(node["shape"]):
                        excluded[key] = "generator_capacity"
                        continue
                by_name[name].append(key)
                options[key] = [match["nodes"], cost]
    pairs, seen = [], set()
    for a, b, cost in catalog["interactions"]:
        pair = frozenset((a, b))
        require(
            len(pair) == 2 and pair <= by_name.keys() and pair not in seen,
            "unknown or duplicate interaction",
        )
        seen.add(pair)
        if cost is not None:
            _cost(cost)
        for left in by_name[a]:
            for right in by_name[b]:
                if set(options[left][0]).isdisjoint(options[right][0]):
                    require(len(pairs) < 256, "too many interactions")
                    pairs.append([left, right, cost])
    unpriced = set(nodes) - {n for covered, _ in options.values() for n in covered}
    blocked = {n for key in excluded for n in matches[key]["nodes"]}
    gaps = [
        dict(node=n, op=nodes[n]["op"], reason="no_reviewed_match")
        for n in sorted(unpriced - blocked)
    ]
    plan = None
    if not unpriced:
        try:
            plan = cover(
                list(nodes),
                options,
                pairs,
                intervention={
                    key: {"reuse": 0, "adapt": 2, "new": 4}[matches[key]["mode"]] for key in options
                },
            )
        except ValueError as exc:
            if str(exc) != "no verified feasible cover":
                raise
            gaps.append(dict(reason="no_verified_feasible_cover"))
    if plan is None:
        affected = {
            matches[key]["output"]
            for key in excluded
            if not unpriced or unpriced.intersection(matches[key]["nodes"])
        }
        for root in sorted(affected):
            gaps.append(dict(node=root, op="silu_mul", reason="generator_capacity"))
    tasks, generation = [], []
    selection = plan["selected"] if plan else []
    owners = {node: key for key in selection for node in matches[key]["nodes"]}
    for key in sorted(selection, key=lambda k: int(matches[k]["output"][1:])):
        task = matches[key]
        dependencies = sorted({owners[n] for n in task["inputs"].values() if n in owners})
        owner = {
            "reuse": "ascend-architecture-fit",
            "adapt": "ascend-source-map",
            "new": "ascend-operator-optimization",
        }[task["mode"]]
        tasks.append(
            dict(
                id=key,
                entry=catalog["class_name"] + ".forward",
                depends_on=dependencies,
                owner_skill=owner,
                **task,
            )
        )
        if task["mode"] == "new":
            root = task["output"]
            gaps.append(dict(node=root, op=task["implementation"], reason="requires_generation"))
            if task["implementation"] == gated_norm.KIND:
                exact = _match(gated_norm.pattern(), root, nodes, users)
                require(
                    graph["class_name"] == gated_norm.OWNER
                    and exact
                    and exact["nodes"] == task["nodes"]
                    and exact["inputs"] == task["inputs"],
                    "RMSNormGated generator boundary mismatch",
                )
                generation.append(
                    dict(
                        kind=gated_norm.KIND,
                        node=root,
                        shape=nodes[root]["shape"],
                        dtype=graph["dtype"],
                        graph_sha256=graph["graph_sha256"],
                        source_sha256=graph["source_sha256"],
                        eps=nodes["n0"]["eps"],
                    )
                )
            if task["implementation"] == "silu_mul":
                generation.append(
                    dict(
                        kind="silu_mul",
                        node=root,
                        shape=nodes[root]["shape"],
                        dtype=graph["dtype"],
                        graph_sha256=graph["graph_sha256"],
                    )
                )
    return dict(
        graph,
        schema="switch-graph/v1",
        catalog_sha256=digest(catalog),
        matches=matches,
        **({"excluded": excluded} if excluded else {}),
        plan=plan,
        gaps=gaps,
        framework_tasks=tasks,
        generation_tasks=generation,
        deployment_permitted=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model")
    cli.add_argument("catalog")
    cli.add_argument("--config")
    args = cli.parse_args()
    print(json.dumps(analyze(args.model, args.catalog, config_path=args.config), indent=2))

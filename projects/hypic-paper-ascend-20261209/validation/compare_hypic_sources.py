"""Audit which original v2p2 functions are unchanged in the installed 0.30 source.
Usage: python -B compare_hypic_sources.py PATH_TO_V2P2 PATH_TO_HYPIC_ASCEND_PACKAGE
"""
import ast
import hashlib
import json
from pathlib import Path
import sys


def definitions(path):
    tree = ast.parse(path.read_bytes())
    functions = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            functions[node.name] = ast.dump(node, include_attributes=False)
        if isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, ast.FunctionDef):
                    functions[node.name+"."+member.name] = ast.dump(member, include_attributes=False)
    return functions


def compare(archive, installed):
    digest = hashlib.sha256()
    for path in sorted(installed.rglob("*.py")):
        digest.update(path.relative_to(installed).as_posix().encode() + b"\0" +
                      hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() not in {
        "9fa75d60e0dfb59c0edf230a440ed3ec54a44373e47f5aa94feb58dde625b54c",
        "1b3e25aeaca9b09fbbb62c390b63bbaab5b96769f390743d2979223a404867b6",
    }:
        raise ValueError("expected the tested dev5 or dev6 wheel source")
    result = {}
    for name in ("gdn", "fa", "batch"):
        old = archive/("vllm_hypic_"+name+".py")
        new = installed/"core"/(name+".py")
        a, b = definitions(old), definitions(new)
        shared = sorted(a.keys() & b.keys())
        result[name] = dict(archived=hashlib.sha256(old.read_bytes()).hexdigest(),
                            installed=hashlib.sha256(new.read_bytes()).hexdigest(),
                            identical=[k for k in shared if a[k] == b[k]],
                            changed=[k for k in shared if a[k] != b[k]],
                            old_only=sorted(a.keys() - b.keys()), new_only=sorted(b.keys() - a.keys()))
    return dict(installed=digest.hexdigest(), modules=result)


if __name__ == "__main__":
    print(json.dumps(compare(*map(Path,sys.argv[1:])), indent=2))

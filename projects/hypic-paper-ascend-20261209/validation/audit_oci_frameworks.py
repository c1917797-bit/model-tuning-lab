"""Read the pinned local OCI layers and compare the two installed framework package trees."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

MANIFEST = "61584d790fa3668e7c43f0eb50a3e3a86d94b3eed15bce5ac82391ed383df229"
CONFIG = "74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db"
TREES = ("vllm-workspace/vllm/vllm/", "vllm-workspace/vllm-ascend/vllm_ascend/")


def digest(f):
    m = hashlib.sha256()
    for chunk in iter(lambda: f.read(2**20), b""):
        m.update(chunk)
    return m.hexdigest()


def read_pin(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path.name} changed")
    return json.loads(data)


def selected(name):
    return name.startswith(TREES) and "__pycache__" not in name.split("/") and not name.endswith(".pyc")


def fingerprint(mapping):
    return hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()


def audit(root):
    manifest = read_pin(root/"image-manifest.json", MANIFEST)
    read_pin(root/"image-config.json", CONFIG)
    if manifest["config"]["digest"] != "sha256:"+CONFIG:
        raise ValueError("config mismatch")
    archive, sources = {}, []
    for layer in manifest["layers"]:
        key = layer["digest"].removeprefix("sha256:")
        path = root/"oci-vllm030"/"blobs"/"sha256"/key
        with path.open("rb") as f:
            if path.stat().st_size != layer["size"] or digest(f) != key:
                raise ValueError("layer digest "+key)
        changes = {}
        removed = []
        # Limit the buffered decompressed data when many tiny files share a block.
        with tarfile.open(path, mode="r:gz") as tar:
            for entry in tar:
                name = str(PurePosixPath(entry.name)).lstrip("/")
                short = PurePosixPath(name).name
                if short.startswith(".wh."):
                    parent = str(PurePosixPath(name).parent)
                    removed.append((parent if short==".wh..wh..opq" else parent+"/"+short[4:]).lstrip("./"))
                    continue
                if not selected(name) or entry.isdir():
                    continue
                if entry.issym():
                    changes[name] = "link:"+entry.linkname
                elif entry.islnk():
                    target = str(PurePosixPath(entry.linkname)).lstrip("/")
                    changes[name] = changes.get(target) or archive[target]
                elif entry.isfile():
                    with tar.extractfile(entry) as f:
                        changes[name] = digest(f)
                else:
                    raise ValueError("unsupported file "+name)
        for prefix in removed:
            archive = {k:v for k,v in archive.items() if not (k==prefix or k.startswith(prefix+"/"))}
        archive.update(changes)
        if changes:
            sources.append(dict(layer=key, files=len(changes)))
    live = {}
    base = root/"rootfs"
    for tree in TREES:
        for path in (base/tree).rglob("*"):
            name = path.relative_to(base).as_posix()
            if selected(name):
                if path.is_symlink():
                    live[name] = "link:"+os.readlink(path)
                elif path.is_file():
                    with path.open("rb") as f:
                        live[name] = digest(f)
    mismatch = sorted(n for n in set(live)|set(archive) if live.get(n)!=archive.get(n))
    if not all(any(k.startswith(t) for k in archive) for t in TREES):
        raise ValueError("missing framework sources")
    return dict(manifest=MANIFEST, config=CONFIG, layers=len(manifest["layers"]),
                sources=sources, trees={tree:sum(k.startswith(tree) for k in archive) for tree in TREES},
                expected=fingerprint(archive), observed=fingerprint(live),
                exact_match=archive==live, differences=mismatch)


if __name__=="__main__":
    result = audit(Path(sys.argv[1]))
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["exact_match"] else 2)

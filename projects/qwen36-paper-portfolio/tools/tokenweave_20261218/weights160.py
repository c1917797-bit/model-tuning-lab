"""On the deployment node only. Bind both profiles to the bytes of all model shards."""
from hashlib import sha256
from pathlib import Path
import json
import re
import sys
import time

PIN="3ebc83ee545cc54cb2558d805802d4a4e9da42c316d1b248846debee545b99c9"

def need(ok,msg):
    if not ok:
        raise ValueError(msg)

def listing(manifest):
    need(sha256(manifest.read_bytes()).hexdigest()==PIN,"weight list")
    files={}
    for line in manifest.read_text().splitlines():
        match=re.fullmatch(r"([a-f0-9]{64})  (model-[0-9]{5}-of-00018\.safetensors)",line)
        need(match and match[2] not in files,"ambiguous manifest")
        files[match[2]]=match[1]
    need(set(files)=={f"model-{i:05d}-of-00018.safetensors" for i in range(1,19)},"missing weights")
    return files

def stat(p):
    need(p.is_file() and p.resolve()==p,"weight path")
    s=p.stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]

def audit(root,manifest,deep):
    files=listing(manifest)
    need({p.name for p in root.glob("*.safetensors")}==set(files),"weight inventory")
    before={n:stat(root/n) for n in files}
    start=time.monotonic()
    size=0
    if deep:
        for name,value in files.items():
            h=sha256()
            with (root/name).open("rb") as f:
                for block in iter(lambda:f.read(4<<20),b""):
                    h.update(block)
                    size+=len(block)
                    time.sleep(max(0,start+size/(280<<20)-time.monotonic()))
            need(h.hexdigest()==value and before[name]==stat(root/name),"weight changed "+name)
        need(size==sum(x[2] for x in before.values()),"bytes")
    need({n:stat(root/n) for n in files}==before,"changed in flight")
    return dict(manifest=PIN,shards=before,bytes=sum(x[2] for x in before.values()),count=len(before))

if __name__=="__main__":
    sys.path.insert(0,str(Path.cwd()))
    import score157 as s
    t=s.context(Path(sys.argv[1]).resolve(strict=True),32)
    p=t.wire.verify_ref(s.read(t.h.LEGACY)["runtime_identity"])
    runtime=t.wire.runtime_identity(p)
    root=Path(t.old["argv"][3])
    need(root==Path(t.original[3]),"model path")
    data=audit(root,t.wire.verify_ref(runtime["weights_manifest"]),True)
    print(json.dumps(data,sort_keys=True))

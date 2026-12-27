"""Read only selected process identity evidence for a live default-install service. No secrets saved."""
import json
from pathlib import Path
import sys
import control249 as c

if not __debug__:
    raise RuntimeError("assertions required")
k=int(sys.argv[1])
key=c.label(k)
owner,=c.q.E.glob("tw-"+key+".*")
root=owner/"candidate"
entry=c.read(root/"ENTRY_PLAN.json")
start=c.read(root/"pid.json")
base=entry["plugins"]
assert k in (32,64) and entry["profile"]==k and entry["wheel"]==c.WHEEL
assert not (root/"cleanup.json").exists()
log=(root/"server.stdout").read_text(errors="replace")
markers=c.proof249.ACTIVATION.findall(log)
assert len(markers)==4 and len({r[1] for r in markers})==4, "four activation records required"
pids=[start["pid"]]+sorted(int(row[1]) for row in markers)


def stat(p):
    data=(p/"stat").read_text().rsplit(")",1)[1].split()
    assert data[0]!="Z"
    return int(data[1]),int(data[19])


def evidence(pid):
    p=Path("/proc")/str(pid)
    parent,birth=stat(p)
    process=p
    chain=[]
    while process.name!=str(start["pid"]):
        chain.append(int(process.name))
        assert len(chain)<8
        process=p.parent/str(stat(process)[0])
    assert stat(process)[1]==start["start_ticks"]
    env=dict(item.split(b"=",1) for item in (p/"environ").read_bytes().split(b"\0") if b"=" in item)
    assert env[b"VLLM_PLUGINS"].decode()==base and env[b"VIRTUAL_ENV"].decode()==str(c.VENV)
    assert env[b"TMPDIR"].decode()==entry["tmp"] and b"PYTHONHOME" not in env
    assert not any(key.startswith(b"Q38_WEAVE") for key in env)
    paths=env[b"PYTHONPATH"].decode().split(":")
    assert all(x and not (Path(x)/"q38_weave").exists() for x in paths)
    assert (p/"exe").resolve(strict=True)==c.PY.resolve(strict=True)
    assert stat(p)==(parent,birth)
    return dict(pid=pid,ticks=birth,ancestor=process.name,verified=True)


print(json.dumps(dict(profile=k,owner=owner.name,entry=c.tag(entry),processes=[evidence(p) for p in pids],
    plugins=base,default_install=True,plugin_path_injected=False,explicit_mode_or_log_dir=False,
    formal=False,lossless=False),sort_keys=True))

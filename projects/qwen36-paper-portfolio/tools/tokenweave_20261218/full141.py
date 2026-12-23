"""One sealed serial shard for native and S38. Never relabel a shard as a full run."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import json
import os
import signal
import sys
import time
import uuid

import smoke57 as s
from smoke57 import need, pin, ROLES

SMOKE = "7d46d8a46691aa4be3820a767adf2baca6ea81a0b742865d659f9ea82d718eee"
SCOPE = "S141-frozen-full-shard-000"


def check_rows(spec, items, wire):
    digest = sha256()
    need(len(items) == spec["count"] == 128 and spec["task"] == "GSM8K"
         and spec["first_ordinal"] == 0, "shard selection")
    for j, (row, body, identity) in enumerate(items):
        need(row["task"] == "GSM8K" and row["ordinal"] == j and
             identity["id"] == row["id"] and identity["ordinal"] == j and
             identity["task"] == row["task"] and identity["body_sha256"] == wire.C.digest(body),
             "case identity")
        s.check_body(row, body)
        digest.update(wire.C.canonical(identity)+b"\n")
    need(digest.hexdigest() == spec["request_index_sha256"], "frozen request index")


def selected(d):
    pin(Path(s.__file__).resolve(), "50a6c565d44feb776ce3123bc3f62a66cfd56d957b4809ba647732edf77e38fe")
    smoke = json.loads(pin(d/"tw137-graded.GZF9QuS7/grades/compare.json", SMOKE))
    need(smoke["all_tasks_preserved"] and smoke["smoke_only"] and
         set(smoke["tasks"]) == set(s.SCORED), "unqualified smoke")
    t = s.setup(d)
    import full_quality_owner as o
    import readback_full_quality as rb
    for m in (o, rb):
        need(Path(m.__file__).parent == d.parent.parent/"qwen38-v030-quality-full-ready.ERGCUUjW", "reader origin")
    f, w, catalog, parts = o.frozen()
    spec = f["shards"][0]
    need(parts[0] == spec and len(f["shards"]) == 123 and
         f["task_counts"] == {"GSM8K":1319,"HumanEval":164,"MMLU":14042} and
         catalog["execution_plan"]["concurrency"] == 1 and
         f["generation"]["thinking_enabled_by_frozen_prompt"] is False, "full contract")
    (_, rows), = o.phase_rows(w, catalog, [spec], "full")
    with ExitStack() as stack:
        sources = o.opens(w, catalog, stack)
        items = []
        for row in rows:
            body = w.request_body(catalog, row, f["alias"], sources)
            items.append((row, body, o.frozen_body_entry(w, row, body)))
    check_rows(spec, items, w)
    return t, (o, rb, w, f, catalog, spec, items)


def entry(t, arm, root, port, data):
    plan, files = s.make(t, arm, root, port)
    del plan["wave"]
    plan.update(stage=SCOPE, index=0, spec=data[5], concurrency=1, smoke=SMOKE,
                generation=data[3]["generation"], full_complete=False)
    return plan, files


def collect(data, root, endpoint, link, until):
    o, rb, w, f, catalog, spec, items = data
    nonce = uuid.uuid4().hex
    directory = root/"shard-000"
    directory.mkdir(mode=0o700)
    doc = dict(owner=link, phase="full", index=0, spec=spec)
    planned = o.write(directory/"SHARD_PLAN.json", dict(doc, rows=[i[0] for i in items]))
    entries = []
    total = 0

    def send(folder, task, key, body, suffix):
        remaining = until-time.monotonic()
        need(remaining > 0, "arm time exhausted")
        folder.mkdir(mode=0o700)
        return w.wire_case(folder, task, key, body, f"qwen38-v030-quality-{nonce}-{suffix}",
                           endpoint, min(300, remaining))

    for row, body, identity in items:
        suffix = "%05d" % row["ordinal"]
        ref, wire, size = send(directory/("case-"+suffix), row["task"], row["id"], body, suffix)
        need(0 < size <= w.MAX_RESPONSE_BYTES, "raw body size")
        entries.append(dict(record=ref, wire_ref=wire, request_index=identity))
        total += size
        print("completed", len(entries), flush=True)
    check_rows(spec, items, w)
    sealed = o.write(directory/"SHARD_COMPLETE.json", dict(doc, plan=planned, entries=entries,
                                                           raw_response_bytes=total))
    barrier, wire, _ = send(root/"retirement-barrier", "retirement-barrier", "native-1-token",
                            dict(items[0][1], max_tokens=1, ignore_eos=True), "retirement-barrier")
    return dict(nonce=nonce, sealed=sealed, barrier=barrier, barrier_wire=wire)


def run(t, arm, data):
    h=t.h
    owner=h.owner_dir()
    need(owner.parent==t.ctx.scope,"owner")
    root=owner/ROLES[arm]
    root.mkdir(mode=0o700)
    port=h.open_port()
    plan,files=entry(t,arm,root,port,data)
    env=dict(t.ctx.env)
    if arm=="B":
        more,pins=t.ctx.mp.stage(h,root,t.old["spec"])
        need((more,pins)==(plan["plugin_env"],plan["plugin_hashes"]),"B staging")
        t.q.check_site(root,files)
        env.update(more)
    else:
        need(not (root/"site").exists() and "PYTHONPATH" not in env and env["VLLM_PLUGINS"]==h.BASE,"native A")
    entry_file=root/"ENTRY_PLAN.json"
    h.write(entry_file,plan)
    link=t.f.ref(entry_file)
    service=None
    def abort(*_):
        raise SystemExit(124)
    old=signal.signal(signal.SIGTERM,abort)
    try:
        until=time.monotonic()+4320
        service=h.start(plan["argv"],env,root)
        pid=service.pid
        def start_ticks():
            return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19])
        birth=start_ticks()
        h.write(root/"pid.json",dict(pid=pid,start_ticks=birth))
        url=f"http://127.0.0.1:{port}"
        h.ready(service,url)
        need(service.poll() is None and birth==start_ticks(), "owner readiness")
        print("ready",arm,flush=True)
        os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
        result=collect(data,root,url+"/v1/completions",link,until)
        need(service.poll() is None and start_ticks()==birth and result,"service identity")
        h.write(root/"completed.json",dict(shard=result,entry=link,pid=pid,start_ticks=birth))
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        try:
            if service is not None:
                h.stop(service,root)
        finally:
            signal.signal(signal.SIGTERM,old)
    need(service.returncode==0,"server cleanup")



def reopen(t, arm, owner, data):
    o, rb, w, f, cat, spec, items = data
    need(owner.parent==t.ctx.scope and owner.resolve(strict=True)==owner, "owner")
    t.q.audit.closed(owner)
    root=owner/ROLES[arm]
    path=root/"ENTRY_PLAN.json"
    plan=t.q.read(path)
    expected,files=entry(t,arm,root,plan["port"],data)
    need(plan==expected, "plan mismatch")
    if arm=="B":
        t.q.check_site(root,files)
    else:
        need(not any((root/name).exists() for name in ("site","q38_resident38","q38_weave")), "native site")
    completed=t.q.read(root/"completed.json")
    pid=t.q.read(root/"pid.json")
    need(completed["entry"]==t.f.ref(path) and pid=={k:completed[k] for k in pid}
         and t.q.read(root/"cleanup.json")==dict(pid=pid["pid"],server_exit=0), "invalid cleanup")
    shard = completed["shard"]
    answers = []
    def verify(row, ids, text):
        need(0 < len(ids) <= 2048 and row == items[len(answers)][0], "answer")
        answers.append((row, ids, text))
        return {"correct": None}
    with ExitStack() as stack:
        sources = o.opens(w, cat, stack)
        checks, first = rb.replay_shard(w, dict(cat, alias=f["alias"]), root/"shard-000",
                "full", 0, spec, [i[0] for i in items], shard["nonce"], completed["entry"],
                shard["sealed"], sources, verify)
    rb.raw_response(w, root/"retirement-barrier", shard["barrier"], shard["barrier_wire"],
                    "qwen38-v030-quality-"+shard["nonce"]+"-retirement-barrier",
                    dict(first, max_tokens=1, ignore_eos=True))
    need(len(checks) == len(answers) == len({x["response_id"] for x in checks}) == spec["count"],
         "incomplete responses")
    return plan, answers, checks


def main():
    action, base, *args = sys.argv[1:]
    t, data = selected(Path(base).resolve(strict=True))
    if action=="plan":
        left,right=[entry(t, a, Path("/plan")/ROLES[a], 1, data)[0] for a in ("A","B")]
        need(left["argv"]==right["argv"] and left["base_env_sha"]==right["base_env_sha"]
             and not left["plugin_hashes"] and right["plugin_hashes"], "different stack")
        out=dict(spec=data[5],concurrency=1,smoke=SMOKE,perf=s.MEASURE,ready=s.READY,
                 plugins=right["plugin_hashes"],env=left["base_env_sha"],formal=False)
    elif action=="run":
        return run(t, args[0], data)
    elif action=="audit":
        _, answers, checks = reopen(t, args[0], Path(args[1]), data)
        out=dict(arm=args[0],count=len(checks),tokens=sum(len(i[1]) for i in answers),
                 stopped=sum(x["finish_reason"]=="stop" for x in checks),full=False)
    else:
        raise ValueError(action)
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()

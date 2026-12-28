"""Two non-timing observers on the sealed S252 round-two admission hypothesis.
No answer is exposed to the server. No experiment modifies either installed package.
"""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

import observe291 as obs
import control284 as parent
from control284 import q, n, c, check, digest, read, save, tag

HERE = Path(__file__).resolve().parent
SOURCE = q.E/"tw202-pairs.control284.7qYeCbI7"
BIND = "2c8564d71bc40577df736601a106ce83c0a5be5cc7fcf468454a653d16a26a7d"
SEAL = "588d8985b0ce67763accc7b86d5ea2999ca38d80b89e145b4154020723840643"
CLAIM = q.E/"tw291-claim.json"
PROG = [sys.executable, "-B", str(HERE/"state291.py")]
ROLES = {"state291-a": "Aobs", "state291-b": "Bobs"}
CASE = "ctrl284-r2"


def fixed(pin):
    check(HERE == Path.cwd() == q.HERE == n.HERE and HERE.name.startswith("tw202-pairs.state291."),
          "scope")
    window = q.guard(pin)
    for folder, binding in [(SOURCE, BIND), (c.X, c.PARENT), (parent.B, parent.BPIN)]:
        check(folder.resolve(strict=True) == folder and digest(folder/"launch.sha256") == binding,
              "binding")
        sp.run(["sha256sum", "--quiet", "-c", "launch.sha256"], cwd=folder, check=True)
    check(read(parent.B/"identity.json") == read(q.E/"tw252-claim.json") and
          digest(parent.B/"report64.json") == parent.REPORT and digest(c.X/"report64.json") == c.REPORT and
          read(parent.B/"terminal.json") == dict(report=parent.REPORT, timing_only=True) and
          digest(SOURCE/"terminal.json") == SEAL and read(SOURCE/"identity.json") == read(q.E/"tw284-claim.json"),
          "parents")
    for key, pin0 in read(SOURCE/"terminal.json")["results"].items():
        file = SOURCE/(key+".json")
        check(digest(file) == pin0 and read(file)["three"]["response_control_exact"], "control mismatch")
    for line in (SOURCE/"launch.sha256").read_text().splitlines():
        h, name = line.split()
        check(digest(HERE/name) == h, "control source")
    return window


def release(root=None):
    # S284 uses an older reader. Use S252's bound reader *in S252* for the 0.2.1 wheel.
    code = ("import json,sys,deploy183,control242; from pathlib import Path; "
            "assert deploy183.WHEEL==sys.argv[1]; print(json.dumps(deploy183.files(None)"
            " if len(sys.argv)==2 else control242.audit_worker(None,Path(sys.argv[2]))))")
    result = json.loads(sp.check_output([sys.executable, "-B", "-c", code, c.WHEEL,
                                        *([] if root is None else [str(root)])],
                                       cwd=parent.B, timeout=90))
    if root is None:
        check(len(result) == 9 and "q38_weave-0.2.1.dist-info/METADATA" in result, "wheel")
    return result


def entry(t, plan, root, port, pin, stamp, src, create=False):
    role = root.name
    common = plan["runtime"]["common_server"]
    args = common["argv_template"].copy()
    args[args.index("--port")+1] = str(port)
    check(role in ROLES.values() and n.profile(args, 64) == common and
          not any(x.split("=")[0].replace("_", "-") == n.OPTION for x in args) and
          t.env["VLLM_PLUGINS"] == t.h.BASE and "q38_" not in t.h.BASE and
          not any(x.startswith("Q38_") or x == "PYTHONPATH" for x in t.env), "stock")
    f = n.package(src[1])
    check(not f.keys() & obs.files().keys(), "plugin collision")
    pins = n.install(root/"site", {**f, **obs.files()}, create)
    overlay = dict(PYTHONPATH=str(root/"site"), VLLM_PLUGINS=t.h.BASE+",q38_wave,q38_observe",
                   Q38_WAVE=str(root/"q38_wave"), **obs.env(root))
    wheel = None
    if role == "Bobs":
        overlay["VLLM_PLUGINS"] += ",q38_weave"
        overlay["PYTHONPATH"] += os.pathsep+str(parent.B/"site")
        overlay.update(Q38_WEAVE_MODE="measure", Q38_WEAVE_DIR=str(root/"q38_weave"))
        wheel = dict(sha256=c.WHEEL, files=release())
    env = dict(t.env, **overlay)
    spec = dict(profile=64, intent=n.INTENT, arm=role, owner=root.parent.name, port=port, launch=pin,
                main=stamp, common=plan["common"], argv=args, plugins=pins, plugin_env=overlay,
                source=src[0], order_hash=tag(src[1]), wheel=wheel, pool=c.POOL, formal=False,
                profiling=False, env=n.score.q.sha_env(env), base_env=n.score.q.sha_env(t.env),
                **obs.add_plan())
    return spec, env


def run(t, plan, pin, stamp, src, key):
    owner = t.h.owner_dir()
    meta, start, left = n.lease.live(t, owner)
    check(owner.parent == HERE.parent and owner.name.startswith("tw-"+key+".") and
          meta == stamp and left > 2100, "admission")
    root = owner/ROLES[key]
    root.mkdir(mode=0o700)
    for name in ["q38_wave", "q38_observe"] + (["q38_weave"] if root.name == "Bobs" else []):
        (root/name).mkdir(mode=0o700)
    port = t.h.open_port()
    spec, env = entry(t, plan, root, port, pin, stamp, src, True)
    save(root/"ENTRY_PLAN.json", spec)

    def capture():
        check(entry(t, plan, root, port, pin, stamp, src) == (spec, env), "changed")
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
        n.diag.collect(t, root, port, start+1530, tag(spec), intent=n.INTENT)
    n.runner.serve(t, root, spec["argv"], env, port, capture)
    check(entry(t, plan, root, port, pin, stamp, src) == (spec, env), "post")
    print("OBSERVED_TREE", n.runner.tree(root), flush=True)


def audit(t, plan, pin, stamp, src, key):
    owner = q.owner(key)
    role = ROLES[key]
    path = owner/role
    n.score.qa.closed(owner)
    check(n.lease.closed(t, owner) == stamp and not (set(ROLES.values())-{role}) &
          {x.name for x in owner.iterdir()}, "owner")
    log = owner/"stdout.log"
    tree = n.runner.tree(path)
    check((owner/"SHA256SUMS").read_text().splitlines().count(digest(log)+"  stdout.log") == 1 and
          log.read_text().splitlines().count("OBSERVED_TREE "+tree) == 1, "tree")
    spec = read(path/"ENTRY_PLAN.json")
    check(spec == entry(t, plan, path, spec["port"], pin, stamp, src)[0] and
          read(path/"cleanup.json") == dict(pid=read(path/"pid.json")["pid"], server_exit=0), "cleanup")
    result = read(path/"client/CLIENT_RESULT.json")
    check(result["intent"] == n.INTENT and result["diagnostic_only"] and result["binding"] == tag(spec),
          "intent")
    pool = c.CAPACITY(path, 64)
    stats, _ = n.score.readback(t, path, "A")  # transport only, S252 checks B activation below
    rows = n.order174.packets(path, 64, stats["client_sha256"])
    trace = path/"q38_wave"
    code = spec["plugins"]["tw_wave.py"]
    a, api, ah = n.audit_wave.stream(trace, "api", code)
    b, core, bh = n.audit_wave.stream(trace, "core", code)
    check(a != b and len(list(trace.iterdir())) == 2, "traces")
    cases = dict(zip(map(n.tw_wave.content, t.prompts), (rows["rows"][k] for k in t.h.KEYS), strict=True))
    _, _, info = n.natural22.validation(src[1])(api, core, cases, 65536)
    check(info["verified_native_enqueues"] == 34 and info["all_queued_in_dispatch_order"] and
          info["complete_single_wave"] and info["measured_waves"] == [32], "real enqueues")
    proof = None
    if role == "Bobs":
        evidence = release(path)
        proof = evidence["proof"]
        check(evidence["pool"] == pool and proof["direct_calls"] > 0 and
              proof["mixed_events"] == stats["mixed_steps"] and proof["resident"] == 692 and
              proof["projection_rows"] and proof["input_checks"] == proof["output_checks"] == 0, "activation")
    state = obs.inspect_arm(path, role)
    eq = n.outcome(src[3], rows)
    return dict(owner=owner.name, manifest=digest(owner/"SHA256SUMS"), tree=tree, entry=tag(spec),
                source=src[0], api=ah, core=bh, order=info, pool=pool, client=stats["client_sha256"],
                projection=proof, observed=state["summary"], matches_s252=eq["all_ids_equal"],
                widths=eq["same_packet_widths"], geometry=eq["same_frames"], formal=False), state, rows


def compare(results):
    (a, left, x), (b, right, y) = results
    state = obs.compare(left, right)
    stream = n.outcome(x, y)
    same = all(r["pool"] == c.POOL and r["matches_s252"] and r["widths"] and r["geometry"] for r in (a, b))
    return dict(formal=False, accepted=False, lossless=False, target=state,
                bound_response=same, stream={k:stream[k] for k in
                    ("all_ids_equal", "same_packet_widths", "same_frames", "comparison")},
                observed_exact=same and state["exact"] and stream["all_ids_equal"]
                               and stream["same_packet_widths"] and stream["same_frames"])


def child(act, pin, key):
    t, plan, _, src, delta = parent.pair(CASE)
    _, stamp = n.lease.bound(t.d.parent, q.E)
    pre = dict(order=tag(src[1]), source=src[0], pool=c.POOL, matched=delta["matched"], launch=pin,
               observer=obs.add_plan()["plugin_hashes"]["tw_observe.py"], wheel=c.WHEEL, formal=False)
    ref = read(SOURCE/(CASE+".json"))
    check(pre["order"] == ref["plan"]["order"] and pre["source"] == ref["plan"]["source"] and
          pre["matched"] == 3, "round")
    if act == "check":
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            for role in ROLES.values():
                root = Path(tmp)/role
                root.mkdir()
                entry(t, plan, root, 12345, pin, stamp, src, True)
        print(json.dumps(pre, sort_keys=True))
        return
    check(read(HERE/"identity.json") == read(CLAIM) and read(CLAIM)["plan"] == pre, "claim")
    if act == "run":
        return run(t, plan, pin, stamp, src, key)
    if act == "audit":
        result = audit(t, plan, pin, stamp, src, key)[0]
    else:
        check(act == "pair" and key == "both", "action")
        arms = [audit(t, plan, pin, stamp, src, k) for k in ROLES]
        check(all(read(HERE/(k+".json")) == v[0] for k, v in zip(ROLES, arms, strict=True)), "readback")
        result = compare(arms)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


def main(act, pin, *args):
    window = fixed(pin)
    if act != "collect":
        check((act == "check" and not args) or (act == "pair" and args == ("64", "both")) or
              (act in ("run", "audit") and len(args) == 2 and args[0] == "64" and args[1] in ROLES), "mode")
        return child(act, pin, args[-1] if args else None)
    check(not args and not CLAIM.exists() and not any(list(q.E.glob("tw-"+k+".*")) for k in ROLES),
          "duplicate")
    q.live(window)
    pre = json.loads(sp.check_output([*PROG, "check", pin], timeout=400))
    ident = dict(job=HERE.name, pid=os.getpid(), plan=pre, until=window["utc_stop"], formal=False,
                 ticks=int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]))
    save(CLAIM, ident)
    save(HERE/"identity.json", ident)
    try:
        q.PROGRAM = PROG
        previous = q.handoff()
        seals = {}
        for key in ROLES:
            previous = q.take(pin, window, 64, key, previous)
            result = json.loads(sp.check_output([*PROG, "audit", pin, "64", key], timeout=640))
            path = HERE/(key+".json")
            save(path, result)
            seals[key] = digest(path)
            q.log("audited", key=key, pool=result["pool"], geometry=result["geometry"],
                  matches_s252=result["matches_s252"])
            if key == "state291-a":
                check(result["pool"] == c.POOL and result["geometry"] and result["matches_s252"] and
                      result["widths"], "observer changed A")
                time.sleep(60)
        report = json.loads(sp.check_output([*PROG, "pair", pin, "64", "both"], timeout=1000))
        save(HERE/"result.json", report)
        save(HERE/"terminal.json", dict(arms=seals, result=digest(HERE/"result.json"), formal=False))
    except BaseException as exc:
        save(HERE/"failure.json", dict(error=str(exc)[:240]))
        raise


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])

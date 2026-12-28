"""Symmetric, diagnostic-only Q64 sampling and target-state witness.

The launcher binds the wheel, MAIN receipt, natural capacity, request order
and engine arguments. Only inspect_arm(...)[“summary”] and compare(...) may
leave the host. A match does not establish free-schedule equality or timing.
"""
from hashlib import sha256
import json
from pathlib import Path
import re
from types import FunctionType

import audit_observe as obs
import cache41 as cache
import first22_probe as first
import free_compare as fc
from q64_audit import check, digest, read
import state38 as state


HERE = Path(__file__).resolve().parent
LENGTH = 65536
PINS = {
    "tw_observe.py": "98c23b009a3acf48a10e667ee0edf218053981ca4433fdb11a9268f2a6b7310e",
    "tw_capture.py": "ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000",
    "first22_probe.py": "93e7f6715fffa2f9b12f6fb1298ecfd0944f1bf39c045294e08ea111c5717696",
    "state38.py": "27a42eda51a97c1485c0bea3d45f8104c5cae670e332d523c0919cf50a976540",
    "cache41.py": "e572e0e870abdc602e6533488f53a2949250a0dfb2beaacd98b5d4e2d6b54b0b",
    "cache41_probe.py": "75f8f902f2b410e4d3dd9b4e9c96710861255be822eb72c20750a8bdb789c9cf",
    "audit_observe.py": "eb460aaa8eafe66306d4f8a4c7397c411ddc9e3412140309ff44f5b91a04e004",
    "free_compare.py": "aac0d79a2a4dcba595741bbcb295e3806f78865d07a4df8001cfb584c9896325",
}

# Install outside q38_weave's forward wrapper regardless of plugin enumeration
# order. The wheel activates *before* calling the stock init_device method.
REGISTRAR = b'''"""Private diagnostic entry point. No changes to the installed wheel."""
from functools import wraps
import os
from pathlib import Path


def register():
    if not os.getenv("Q38_OBSERVE"):
        return
    from vllm_ascend.worker.worker import NPUWorker
    native = NPUWorker.init_device
    if getattr(native, "_observed291", False):
        return

    @wraps(native)
    def initialize(worker, *args, **kwargs):
        result = native(worker, *args, **kwargs)
        from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
        import tw_observe
        import tw_capture
        for module in (tw_capture, tw_observe):
            if Path(module.__file__).resolve() != Path(__file__).resolve().with_name(module.__name__+".py"):
                raise RuntimeError("q38_observe module shadowed")
        previous = NPUModelRunner._model_forward
        if bool(getattr(previous, "_woven", False)) != bool(os.environ.get("Q38_WEAVE_DIR")):
            raise RuntimeError("q38_observe unexpected forward wrapper")
        tw_observe.register()
        if not (getattr(NPUModelRunner._model_forward, "_cache41", False)
                and getattr(NPUModelRunner.sample_tokens, "_first22", False)):
            raise RuntimeError("q38_observe incomplete installation")
        return result

    initialize._observed291 = True
    NPUWorker.init_device = initialize
'''


def _render(base):
    # S154's generic sampler, without any Q32 substitutions or focus hook.
    ext = first.render(base)[len(base):]
    original = b'active=_Context22("first22",default=None)'
    check(ext.count(original) == 1, "first22 context")
    ext = ext.replace(original, b"active=_state26")
    ext += b"\n_state26=_Context22('q64state',default=None)\n" + state.EXTRA
    for before, after in (
        (b"        out = old(self,logits,spec_decode_metadata)",
         b"        audit291=_snapshot38(self,rows,logits,meta) if rank==0 else None\n"
         b"        out = old(self,logits,spec_decode_metadata)"),
        (b"rows=rows,results=results)",
         b'rows=rows,results=results,**({"state38":audit291} if rank==0 else {}))'),
    ):
        check(base.count(before) == 1, "sampler injection")
        base = base.replace(before, after)
    body = base + ext + b"\n" + (HERE/"cache41_probe.py").read_bytes()
    compile(body, "<q38_observe>", "exec")
    return body


def files():
    for name, pin in PINS.items():
        path = HERE/name
        check(not path.is_symlink() and digest(path) == pin, "source binding "+name)
    for module in (obs, cache, first, state, fc):
        check(Path(module.__file__).resolve() == HERE/(module.__name__+".py"), "shadowed reader")
    check(first.LENGTH == cache.LENGTH == state.LENGTH == LENGTH, "Q64 readers")
    return {
        "tw_observe.py": _render((HERE/"tw_observe.py").read_bytes()),
        "tw_capture.py": (HERE/"tw_capture.py").read_bytes(),
        "q38_observe291.py": REGISTRAR,
        "q38_observe-0.1.dist-info/METADATA":
            b"Metadata-Version: 2.1\nName: q38-observe\nVersion: 0.1\n",
        "q38_observe-0.1.dist-info/entry_points.txt":
            b"[vllm.general_plugins]\nq38_observe = q38_observe291:register\n",
    }


def env(root):
    return dict(Q38_OBSERVE=str(Path(root)/"q38_observe"), Q38_OBSERVE_LENGTH=str(LENGTH))


def add_plan():
    return dict(plugin_hashes={k: sha256(v).hexdigest() for k, v in files().items()},
                sources41={k: PINS[k] for k in ("cache41.py", "cache41_probe.py")})


def _plan(root, role):
    check(role in ("Aobs", "Bobs") and root.name == role and
          root.resolve(strict=True) == root, "diagnostic arm directory")
    plan = read(root/"ENTRY_PLAN.json")
    expected = add_plan()
    pin = expected["plugin_hashes"]
    check(plan["sources41"] == expected["sources41"] and
          all(plan["plugin_hashes"][name] == value and
              (root/"site"/name).resolve(strict=True) == root/"site"/name and
              digest(root/"site"/name) == value for name, value in pin.items()),
          "diagnostic site or plan")
    delta = plan["plugin_env"]
    plugins = delta["VLLM_PLUGINS"].split(",")
    check(all(delta[k] == v for k, v in env(root).items()) and
          plugins.count("q38_observe") == 1 and plugins.count("q38_weave") == int(role == "Bobs")
          and not plan.get("formal") and not plan.get("profiling"), "observer environment")
    if role == "Bobs":
        check(delta["Q38_WEAVE_DIR"] == str(root/"q38_weave") and
              delta.get("Q38_WEAVE_MODE", "measure") == "measure", "candidate environment")
    else:
        check("Q38_WEAVE_DIR" not in delta and not (root/"q38_weave").exists(), "control contamination")
    return plan


def _transport(root, role, plan):
    client = root/"client"
    result = read(client/"CLIENT_RESULT.json")
    tag = sha256(json.dumps(plan, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())
    check(result["arm"] == role and result["binding"] == tag.hexdigest() and
          result["diagnostic_only"] is True and not result["error"] and
          len(result["warmups"]) == 2 and len(result["measured"]) == result["concurrency"] == 32,
          "HTTP client")
    cases = {}
    for i, (name, summary) in enumerate(zip(fc.KEYS, result["warmups"]+result["measured"], strict=True)):
        path = client/name
        row = fc.case(path, summary, LENGTH, i >= 2)
        prompt = read(path/"request.json")["prompt"]
        check(len(prompt) == LENGTH, "prompt length")
        cases[obs.token_hash(prompt)] = row
    rows = list(cases.values())
    release = result["release_ns"]
    check(len(cases) == len({x["response"] for x in rows}) == 34 and
          fc.sha("".join(x["request"] for x in rows).encode()) == fc.INPUTS[LENGTH][1] and
          rows[0]["end"] <= rows[1]["submit"] <= rows[1]["end"] <= release <=
          min(x["submit"] for x in rows[2:]) and
          max(x["submit"] for x in rows[2:]) < min(x["first"] for x in rows[2:]),
          "frozen inputs, warmups or release")
    return cases, release


def _engine(root):
    log = "\n".join((root/("server."+k)).read_text(errors="replace") for k in ("stdout", "stderr"))
    series = [tuple(map(int, x)) for x in fc.FRAME.findall(log)]
    check(len(series) == log.count("Iteration(") > 0 and
          all(x[0] == i for i, x in enumerate(series)) and "FULL_DECODE_ONLY" in log and
          re.search(r"graph captur|capturing.*graph", log, re.I), "graph or engine continuity")
    return [x[1:] for x in series]


def _bind_arm(root, role, plan):
    pid = read(root/"pid.json")
    check(read(root/"cleanup.json") == dict(pid=pid["pid"], server_exit=0), "cleanup")
    cases, release = _transport(root, role, plan)
    pin = plan["plugin_hashes"]["tw_observe.py"]
    frames, pids, pins = obs.trace(root/"q38_observe", LENGTH, pin)
    events, hits, steps, summary = obs.bind(frames, cases, LENGTH, _engine(root))
    for rank, worker in enumerate(pids):
        if rank:
            check(b'"state38"' not in (root/"q38_observe"/f"sample-{rank}.jsonl").read_bytes(),
                  "sampler payload on non-sampler rank")
        if role == "Bobs":
            with (root/"q38_weave"/f"rank-{rank}.jsonl").open("rb") as stream:
                head, hit = json.loads(stream.readline()), json.loads(stream.readline())
            check(head["rank"] == rank and head["pid"] == worker and head["physical"] == rank+2
                  and head["verify"] is False and head["buffers"] == 12 and hit["step"] == 1
                  and hit["calls"] == 63 and hit["n"] == hits[0], "worker activation")
    rows = list(cases.values())
    layout = [f["rows"] for f in frames]
    summary.update(owner=root.parent.name, plan_sha256=digest(root/"ENTRY_PLAN.json"),
                   trace_sha256=pins, sse_set_sha256=fc.sha("".join(x["sse"] for x in rows).encode()),
                   layout_sha256=fc.sha(json.dumps(layout, separators=(",", ":")).encode()))
    arm = dict(rows=rows, events=list(events.values()), steps=steps, layout=layout,
               release=release, pid=pid, summary=summary)
    return arm, frames, pin


def inspect_arm(root, arm):
    """Re-open one closed diagnostic. Never serialize the return value wholesale."""
    root = Path(root)
    plan = _plan(root, arm)
    bound, frames, pin = _bind_arm(root, arm, plan)
    # Reuse first22's complete audit with the composite renderer. Do not
    # mutate its globals, even transiently, while inspecting two owners.
    reader = FunctionType(first.audit.__code__, dict(vars(first), render=_render))
    initial = reader(root, bound)
    check(all("state38" in f and "trace27" not in f for f in frames), "sampler trace schema")
    sample = state._scores([dict(f, trace27=None) for f in frames], initial["records"], bound, pin)
    target = cache.audit(root, bound)
    check(sample["summary"]["steps"] == target["summary"]["steps"] == len(frames) and
          target["summary"]["hashes"] == len(frames)*4*128, "state coverage")
    summary = dict(role=arm, transport=bound["summary"], first_emissions=len(initial["records"]),
                   initial_sha256=initial["trace_sha256"], sample=sample["summary"],
                   cache=target["summary"], formal=False)
    return dict(summary=summary, sample=sample, cache=target, first=initial)


def compare(left, right):
    """Compare every active write and decision. The result contains no raw model data."""
    check([x["summary"]["role"] for x in (left, right)] == ["Aobs", "Bobs"], "control before candidate")
    initial = first.compare(left["first"], right["first"])
    decision = state.compare(left["sample"], right["sample"])
    target = cache.compare(left["cache"], right["cache"])
    differences = []
    arms = {}
    for x in (left, right):
        report = x["summary"]
        role = report["role"]
        sample, writes, transport = report["sample"], report["cache"], report["transport"]
        steps = sample["steps"]
        check(steps == writes["steps"] > 0 and writes["ranks"] == 4 and writes["layers"] == 64
              and writes["hashes"] == 512*steps and report["first_emissions"] == 34
              and sample["committed"] == transport["matched_http_tokens"] == 34*512
              and transport["measured_tokens"] == 32*512, "coverage")
        arms[role] = dict(steps=steps, measured_steps=transport["measured_steps"],
                          measured_mixed=transport["mixed_steps"], measured_drafts=transport["measured_drafts"],
                          accepted=transport["accepted"], unused_bonus=sample["unused_bonus"],
                          hashes=writes["hashes"], totals_over_ranks=writes["totals_over_ranks"])
        if not writes["prior_depth_exact"]:
            prior = writes["first_depth_mismatches"]
            differences.append(dict(scope="prior_depth", role=role, **(prior[0] if prior else {})))
    for scope, result in (("target", target), ("sampler", decision)):
        if result["first_difference"]:
            differences.append(dict(scope=scope, **result["first_difference"]))
    exact = (target["exact"] and decision["ordered_exact"] and decision["comparable_committed"] == 34*512
             and not differences)
    return dict(exact=exact, arms=arms, first_difference=min(differences, default=None,
                key=lambda x: x.get("step", float("inf"))), target=target,
                sample={k: v for k, v in decision.items() if k != "per_request_first"},
                first_emissions=34, first_counts=initial["counts"], ranks=4,
                attention_layers=16, gdn_layers=48, committed=34*512, measured=32*512,
                formal=False, free_schedule=False, full_model_state=False,
                draft_model_state=False, graph_internals=False, untouched_cache=False)

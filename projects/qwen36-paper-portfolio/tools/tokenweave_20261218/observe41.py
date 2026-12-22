"""S41 Q64 diagnostic. B is free, R independently recomputes B's admission order.

Keep the S38 helpers and proof in W. Place this launcher, cache41.py and
cache41_probe.py in a new sibling directory H. Only MAIN may invoke run.
PYTHONPATH="$W:$D/tw19wd:$D/tw22paper" python3 -B "$H/observe41.py" \
    plan B --work "$W" --proof "$W/tw38-lv-proof.json" --pin "$PROOF_PIN"
For R add --candidate B_OWNER. Only audit takes --owner CURRENT_OWNER.
There is no free native arm in this diagnostic and no performance credit.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import observe38 as parent
from observe38 import base, check, digest, native, p, private, sha, state38

HERE = Path(__file__).resolve().parent
PARENT = {
    "proof38.py": "82a667c244ccdb4c5e8266ba707790cb3e5f2f6ccd1ce3ba98e9463f87ed1983",
    "state38.py": "27a42eda51a97c1485c0bea3d45f8104c5cae670e332d523c0919cf50a976540",
    "observe38.py": "bf03e1fd8cb7f337f982c2c3b8432b508d1ff8b99520e5ed8318888e6428c351",
    "oracle38.py": "10380846f5a36b970b8248208f7f2c136a1ab5eab864dc11ec7573d40cf0344c",
    "select37.py": "789d5800618ab756c385071e702cd3b35c29a7d213c7bff04325f76c8f8bde19",
    "pack33.py": "d4e37573a5dc588bfaa16c9ab2d2ef29c5f6435c0793623829b3fff701387465",
}


def derive(ext, pins):
    """Make isolated copies, including the inverse renderer used by state38."""
    check(ext.strip() and sha(ext) == pins["cache41_probe.py"], "probe identity")

    def append(body):
        source = state38.render(body) + ext
        compile(source, "<tw_observe.cache41>", "exec")
        return source

    def render(source, prompt):
        return append(parent.z.render(source, prompt))

    opening = private(state38._open, EXTRA=state38.EXTRA+ext, render=append)
    audit = private(state38.audit, _open=opening)

    def seal(expected):
        def launcher(ctx, root, role, port):
            plan, tree = expected(ctx, root, role, port)
            check(plan["launcher_sha"] == pins["observe41.py"] and
                  plan["plugin_hashes"]["tw_observe.py"] == ctx.rendered["tw_observe.py"],
                  "S41 launcher or observer")
            plan["sources41"] = pins
            return plan, tree
        return launcher

    expected = seal(private(parent.expected, __file__=__file__))
    observe = private(parent.observe, render=render, expected=expected)
    setup = private(parent.setup, render=render)
    replay = private(parent.view, render=render, __file__=__file__)

    def view(ctx, owner, candidate, receipts):
        ordered, old, reader = replay(ctx, owner, candidate, receipts)
        launch = seal(old)
        # Reconstruct the very same extended ENTRY_PLAN when auditing R.
        return ordered, launch, private(reader, expected=launch)

    return NS(setup=setup, render=render, expected=expected, observe=observe,
              view=view, audit=audit, pins=pins)


def load(work):
    check(HERE.parent == work.parent and HERE != work, "separate S41 helper directory")
    for mod in (parent, state38, parent.proof38, parent.proof38.o):
        check(Path(mod.__file__).resolve() == work/(mod.__name__+".py"), "S38 import origin")
    check(all(sha(p.blob(work/name)) == pin for name, pin in PARENT.items()), "S38 helper drift")
    # Delay the auditor import so staging tests can run with a synthetic extension.
    import cache41
    check(Path(cache41.__file__).resolve() == HERE/"cache41.py", "cache auditor origin")
    ext = p.blob(HERE/"cache41_probe.py")
    pins = dict(PARENT)
    for name in ("observe41.py", "cache41.py"):
        pins[name] = sha(p.blob(HERE/name))
    pins["cache41_probe.py"] = sha(ext)
    return derive(ext, pins), cache41


def execute(a):
    audit, replay = a.action == "audit", a.case == "R"
    check(audit == bool(a.owner) and replay == bool(a.candidate), "wrong owner or candidate")
    check(not any(d.is_symlink() for d in (a.work, a.owner, a.candidate, a.proof)
                  if d is not None), "symlink")
    work = a.work.resolve(strict=True)
    api, cache = load(work)
    ctx, receipts = api.setup(work, a.proof, a.pin)

    def target(path):
        dest = path.resolve(strict=True)
        check(dest.parent == ctx.scope and dest.name != ctx.baseline, "owner scope")
        return dest

    def reopen_b(owner):
        live = api.observe(ctx, owner, "Bobs", receipts)
        check(native.covered(live), "unknown direct writes or unchecked projection height")
        arm = live[0][0]
        return live, api.audit(owner/"Bobs", arm), cache.audit(owner/"Bobs", arm)

    role = "Aobs" if replay else "Bobs"
    context, launcher = ctx, api.expected
    if replay:
        b = target(a.candidate)
        candidate, bstate, bcache = reopen_b(b)
        check(bcache["summary"]["prior_depth_exact"] is True, "B prior depth drift")
        context, launcher, reader = api.view(ctx, b, candidate, receipts)
        # Only the launcher plan gets this receipt. The worker receives prompt order only.
        context.binding["cache_summary_sha256"] = sha(json.dumps(
            bcache["summary"], sort_keys=True, allow_nan=False).encode())
    if a.action == "run":
        private(base.run, expected=launcher)(context, role)
        return
    out = dict(arm=a.case, free_admission=not replay, ordered_api_only=replay,
               free_pair=False, prior=ctx.prior, length=65536, output=512,
               simultaneous=True, bs=32, formal=False, formal_performance=False,
               numerical_gate_passed=False, full_state_credit=False, diagnostic_only=True,
               throughput_claim=False, observer=ctx.rendered["tw_observe.py"],
               launcher=digest(__file__), sources41=api.pins)
    if not audit:
        plan, _ = launcher(context, Path("/plan")/role, role, 1)
        check(base.q64.sha_env(ctx.env) == ctx.env_sha and plan["sources41"] == api.pins,
              "environment or helper drift")
        out.update(plan_only=True, plugins=plan["plugin_hashes"], env=plan["plugin_env"],
                   binding=getattr(context, "binding", None))
        return out

    owner = target(a.owner)
    if replay:
        check(owner != b, "independent replay owner required")
        live = reader(context, owner)
        state = api.audit(owner/role, live[0][0])
        current = cache.audit(owner/role, live[0][0])
        comparison = state38.compare(state, bstate)
        delta = cache.compare(current, bcache)
        result = native.compare(context, candidate, live)
        gates = result["gates"]
        gates.update(parent.verdict(result["alignment"], comparison, native.covered(candidate)))
        gates["cache_exact"] = delta["exact"] is True
        result["replay_exact"] = all(gates.values())
        out.update(source=b.name, binding=context.binding, state=comparison, cache=delta,
                   candidate_cache=bcache["summary"], **result)
    else:
        live, state, current = reopen_b(owner)
        out.update(coverage=True)
    out.update(owner=owner.name, cache_summary=current["summary"], **parent.summarize(live, state))
    return out


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("plan", "run", "audit"))
    parser.add_argument("case", choices=("B", "R"))
    for name in ("owner", "candidate", "work", "proof"):
        parser.add_argument("--"+name, type=Path, required=name in ("work", "proof"))
    parser.add_argument("--pin", required=True)
    result = execute(parser.parse_args(argv))
    if result is not None:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        if result.get("replay_exact") is False:
            raise SystemExit(2)


if __name__ == "__main__":
    cli()

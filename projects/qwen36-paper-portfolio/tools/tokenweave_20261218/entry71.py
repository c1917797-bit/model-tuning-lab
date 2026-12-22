"""S71. One Q64 candidate owner, original S38 transport and sparse O2–O6 clocks.

The native arm and the prior verification belong to the same frozen inputs.
Neither generates work here. All clock deltas are diagnostic, including
samples that happen to match an older device interval exactly.
"""
import argparse
from copy import copy
import json
from pathlib import Path
import re
import sys

import observe38 as parent
from observe38 import check, digest, private
import render71
import cycle71_read

HERE = Path(__file__).resolve().parent
NATIVE = "tw38-statea.UOtTjDRv"
ROLE = "Bobs"
TAG = "tw71-c64"
EXPECTED = private(parent.expected, __file__=__file__)
PINS = {
    "tw38-lv-proof.json": "cad33a1adc7b40c7c1b4847446be0dc7e97a1cfc5b1dfccaa536d476aef1f6e8",
    "tw38-statea-audit.json": "05de29a0d04c645d84af0ca1d65f26dee068939fc865b02107423647b12e4e71",
    "tw38-stateb-plan.json": "a31e14c43b9aba6c5bdfd3094c22a6d7ce598edcc35951b2077bac84058ace44",
    "observe38.py": "bf03e1fd8cb7f337f982c2c3b8432b508d1ff8b99520e5ed8318888e6428c351",
    "proof38.py": "82a667c244ccdb4c5e8266ba707790cb3e5f2f6ccd1ce3ba98e9463f87ed1983",
    "oracle38.py": "10380846f5a36b970b8248208f7f2c136a1ab5eab864dc11ec7573d40cf0344c",
    "pack33.py": "d4e37573a5dc588bfaa16c9ab2d2ef29c5f6435c0793623829b3fff701387465",
    "select37.py": "789d5800618ab756c385071e702cd3b35c29a7d213c7bff04325f76c8f8bde19",
    "state38.py": "27a42eda51a97c1485c0bea3d45f8104c5cae670e332d523c0919cf50a976540",
    NATIVE+".evidence": "d98eb913126cb50b91f565ba0480981e83b36154d6379d073db4692e63f4ca69",
}
NATIVE_MANIFEST = "069421e6cd7baef237e99706f6eb7d954bf915dc1854af32c5b9cc3eed0abe2b"


def encoded(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False)+"\n").encode()


def check_plan(old, before, after):
    """Only tw_observe and the bound launcher can differ from the S38 plan."""
    name = "tw_observe.py"
    check(old["arm"] == "B" and old["free_admission"] is old["simultaneous"] is True
          and old["length"] == 65536 and old["bs"] == 32 and old["output"] == 512
          and old["formal"] is old["ordered_api_only"] is False
          and old["binding"] is None and old["launcher"] == PINS["observe38.py"]
          and old["plugins"] == before["plugin_hashes"]
          and old["observer"] == old["plugins"][name]
          and old["env"] == before["plugin_env"]
          and encoded(old["prior"]) == encoded(before["stack_verification"])
          and before["launcher_sha"] == old["launcher"], "S38 reference plan")
    new = after["plugin_hashes"][name]
    check(old["observer"] != new and after == dict(
        before, launcher_sha=digest(__file__),
        plugin_hashes=dict(old["plugins"], **{name:new})), "non-observer drift")


def contexts(work):
    check(work == parent.HERE and work.parent == HERE.parent and HERE != work
          and Path(render71.__file__).resolve().parent == HERE
          and Path(cycle71_read.__file__).resolve().parent == HERE, "S71 scope")
    for fn, pin in PINS.items():
        check(not (work/fn).is_symlink() and digest(work/fn)==pin, "source "+fn)
    reference = json.loads((work/"tw38-statea-audit.json").read_bytes())
    control = work.parent.parent/NATIVE
    check(reference["owner"] == NATIVE and (work/"tw38-statea-exit").read_bytes() == b"0\n"
          and (control/"exit_code").read_bytes() == b"0\n" and not control.is_symlink()
          and digest(control/"SHA256SUMS")==NATIVE_MANIFEST, "native receipt")
    # setup adapts the 32K transport once per process. Isolate B's patched
    # stage and rendered map from A without adapting a second time.
    a, _ = parent.setup(work)
    b = copy(a)
    b.env, b.rendered = dict(a.env), dict(a.rendered)
    receipts = parent.bind(b, work.parent, work/"site", work/"tw38-lv-proof.json",
                           PINS["tw38-lv-proof.json"])
    before, _ = parent.expected(b, Path("/plan")/ROLE, ROLE, 1)
    b = render71.inject(b)
    plan, _ = EXPECTED(b, Path("/plan")/ROLE, ROLE, 1)
    old = json.loads((work/"tw38-stateb-plan.json").read_bytes())
    check_plan(old, before, plan)
    check(a.rendered == old["plugins"] and a.prompts == b.prompts and a.env == b.env
          and parent.base.q64.sha_env(b.env) == b.env_sha == a.env_sha
          and b.scope == control.parent and not getattr(a.mp.stage, "_cycle71", False)
          and not a.prior, "asymmetric transport")
    render71.clock.readers()
    return a, b, receipts, dict(
        expected=plan, sources={n:digest(HERE/n) for n in
                               ("entry71.py","render71.py","cycle71_read.py")},
        native=NATIVE, original=PINS, steps=render71.STEPS, tag=TAG,
        numerical_gate_passed=False, formal=False, timing_authorized=False)


def stamp(ctx, owner):
    check(owner == owner.resolve(strict=True) and owner.parent == ctx.scope
          and re.fullmatch(re.escape(TAG)+r"\.[a-zA-Z0-9]{8}",owner.name),
          "unexpected MAIN owner")
    return encoded(dict(owner=owner.name, role=ROLE, plan=digest(HERE/"plan.json"),
                        env=ctx.env_sha, launch=digest(HERE/"launch.sha256")))


def reopen_native(work, a):
    owner = a.scope/NATIVE
    sealed = (work/"tw38-statea-audit.json").read_bytes()
    old = json.loads(sealed)
    ref = parent.observe(a, owner, "Aobs", None)
    state = parent.state38.audit(owner/"Aobs",ref[0][0])
    # Rebuild the original bytes. Width Counters sort numerically on first
    # encoding. A decode/re-encode pass would sort their string keys instead.
    rebuilt = dict(old, **parent.summarize(ref,state))
    check(encoded(rebuilt) == sealed, "native reread mismatch")
    return ref, state


def audit(work, a, b, receipts, owner):
    check((HERE/"Bobs.start").read_bytes() == stamp(b,owner)
          and (owner/"exit_code").read_bytes()==b"0\n", "candidate receipt")
    ref, left = reopen_native(work,a)
    observe = private(parent.observe, render=render71.render, expected=EXPECTED)
    candidate = observe(b, owner, ROLE, receipts)
    arm = candidate[0][0]
    state = render71.audit(owner/ROLE,arm)
    check(len(candidate[1]) == render71.clock.LIMIT, "focus coverage")
    analysis = cycle71_read.audit(work.parent,owner/ROLE,arm,b.rendered,
                                  length=65536,focus=candidate[1])
    complete = all(len(route)==3 for s in analysis["samples"]
                   for route in s["vtc_marked_consumer_layers_by_rank"])
    probe = None
    if complete:
        probe = render71.clock.readers()[2](b,owner,arm,candidate[1])
        check(probe["rank_sha256"] == analysis["rank_sha256"],"clock cross-check")
    compare = parent.joined(ref,candidate)
    sample = parent.state38.compare(left,state)
    gates = parent.verdict(compare["alignment"],sample,parent.native.covered(candidate))
    gates["all_sampled_vtc_clocks"] = complete
    code = 0 if all(gates.values()) else 2
    return dict(control=NATIVE, owner=owner.name, free_admission=True, coverage=gates["coverage"],
                **parent.summarize(candidate,state), **compare, state=sample, gates=gates,
                probe=probe, cycle=analysis, diagnosis_exit=code, formal=False,
                numerical_gate_passed=False, full_state_credit=False, throughput_claim=False,
                performance_authorized=False, samples_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("action",choices=("plan","control","run","audit"))
    parser.add_argument("work",type=Path)
    parser.add_argument("owner",type=Path,nargs="?")
    args = parser.parse_args()
    check(bool(args.owner)==(args.action=="audit"),"audit owner")
    work = args.work.resolve(strict=True)
    a,b,receipts,plan = contexts(work)
    if args.action=="plan":
        sys.stdout.buffer.write(encoded(plan))
        return 0
    check(encoded(plan)==(HERE/"plan.json").read_bytes(),"launch drift")
    if args.action=="control":
        reopen_native(work,a)
        print(PINS["tw38-statea-audit.json"])
        return 0
    if args.action=="run":
        owner=b.h.owner_dir()
        with (HERE/"Bobs.start").open("xb") as handle:
            handle.write(stamp(b,owner))
        private(parent.base.run,expected=EXPECTED)(b,ROLE)
        return 0
    result=audit(work,a,b,receipts,args.owner)
    sys.stdout.buffer.write(encoded(result))
    return result["diagnosis_exit"]


if __name__=="__main__":
    sys.exit(main())

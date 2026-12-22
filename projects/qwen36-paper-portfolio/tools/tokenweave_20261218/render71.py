"""S71. Add the S35 O2-to-O6 timing window to a verified free S38 Bobs.

Use the original S38 and tw19wd helpers. Call observe38.setup once with the
existing proof, then inject(ctx). Use render for observe38.observe's private
render binding and audit for state38's inverse observer check. The S35
clocks are diagnostic. Do not use the historical cycle35.prepare launcher.
"""
from pathlib import Path
from types import SimpleNamespace as NS

import cycle35 as clock
import observe38 as parent
from observe38 import check, digest, private, sha, state38


PINS = {
    "cycle35.py": "667b99be6d2ff5e56d5d83f097e35c4b9eeaf2bf0ab3b472f731497c9555681b",
    "observe38.py": "bf03e1fd8cb7f337f982c2c3b8432b508d1ff8b99520e5ed8318888e6428c351",
    "state38.py": "27a42eda51a97c1485c0bea3d45f8104c5cae670e332d523c0919cf50a976540",
    "proof38.py": "82a667c244ccdb4c5e8266ba707790cb3e5f2f6ccd1ce3ba98e9463f87ed1983",
}
SUFFIX = "8c5a434d12e79fe6d8715b8e59da0504e3b5f6361f5e55bf9cf28e697ada6af7"
STEPS = (8, 40, 72, 104, 136, 168, 200, 232)


def verify():
    clock.verify()
    check(clock.z is parent.z and clock.HERE == parent.z.HERE and
          clock.STEPS == STEPS and clock.LIMIT == parent.z.LIMIT == 48 and
          clock.CORE == parent.STACK.SITE["tw_lean.py"] and
          clock.VTC == parent.STACK.SITE["vtc22.py"], "S71 observer or service")
    for mod in (clock, parent, state38, parent.proof38):
        path = Path(mod.__file__)
        home = clock.HERE if mod is clock else parent.HERE
        check(not path.is_symlink() and path.resolve() == home/path.name and
              digest(path) == PINS[path.name], "S71 reader drift "+path.name)


def suffix():
    """Only take the clock. S38 already installed the complete S27 sampler."""
    verify()
    source = parent.p.blob(parent.z.HERE/"tw_observe.py")
    prompt = "0"*64
    before = parent.z.render(source, prompt)
    after = clock.render(source, prompt)
    ext = after[len(before):]
    check(after.startswith(before) and sha(ext) == SUFFIX and
          ext.count(b"def _register29(") == ext.count(b"def register():") == 1 and
          b"_snapshot38" not in ext, "S71 cycle suffix")
    return ext


def _extend(observer, ext):
    check(sha(ext) == SUFFIX and observer.endswith(state38.EXTRA) and
          observer.count(state38.BEFORE) == 1 and b"_register29" not in observer,
          "S71 expected single S38 observer")
    source = observer+ext
    compile(source, "<tw_observe.cycle71>", "exec")
    return source


def render(source, prompt):
    """Rebuild the exact worker source for the S38 observation reader."""
    return _extend(parent.render(source, prompt), suffix())


def inject(ctx):
    """Modify one already configured S38 context. Keep the original loader and proof."""
    ext = suffix()
    check(ctx.length == 65536 and len(ctx.prompts) == 34 and
          ctx.prompt == parent.z.OBS.token_hash(ctx.prompts[parent.z.I]) and
          ctx.prior and ctx.prior["verification_only"] is True and
          not getattr(ctx.mp.stage, "_cycle71", False), "S71 verified Bobs only")
    site = ctx.mp.stage.__globals__["HERE"]
    observer = (site/"tw_observe.py").read_bytes()
    source = parent.p.blob(parent.z.HERE/"tw_observe.py")
    check(observer == parent.render(source, ctx.prompt) and
          ctx.rendered == dict(parent.STACK.SITE, **{"tw_observe.py":sha(observer)}),
          "S71 altered observer or candidate")
    extended = _extend(observer, ext)
    pins = dict(ctx.rendered, **{"tw_observe.py":sha(extended)})

    class Site:
        def __truediv__(self, name):
            if name == "tw_observe.py":
                return NS(read_bytes=lambda: extended)
            return site/name

    original = private(ctx.mp.stage, HERE=Site())

    def stage(h, root, spec):
        check(root.name == "Bobs" and spec == parent.spec("Bobs", 65536),
              "S71 candidate scope")
        env, loaded = original(h, root, spec)
        check(loaded == pins and env["Q38_WEAVE_MODE"] == "measure", "S71 staged site")
        return env, loaded

    stage._cycle71 = True
    ctx.mp = NS(**dict(vars(ctx.mp), stage=stage))
    ctx.rendered = pins
    return ctx


def audit(root, arm):
    """Retain the original S38 inverse render and every sample-state check."""
    check(Path(root).name == "Bobs", "S71 Bobs state")
    ext = suffix()
    opening = private(state38._open, EXTRA=state38.EXTRA+ext,
                      render=lambda body: _extend(state38.render(body), ext))
    return private(state38.audit, _open=opening)(root, arm)

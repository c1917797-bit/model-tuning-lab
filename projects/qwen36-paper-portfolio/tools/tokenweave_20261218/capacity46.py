"""S46 Q64 ordered native diagnostic against the sealed S41 B owner.

Use observe41.py plan/run/audit R arguments unchanged. Put this file and
the original tw_capacity.py in J. Use PYTHONPATH=H:W:D/tw19wd:D/tw22paper.
Only MAIN may invoke run. No B launch or free-pair/performance credit.
"""
from pathlib import Path
import re
from types import SimpleNamespace as NS

import observe41 as s41
from observe41 import base, check, digest, private

HERE = Path(__file__).resolve().parent
B_OWNER = "tw41-c3b.DLbb60jg"
MODULE = "tw_capacity.py"
CONTROL = "193c114efd41a83119a4fe4070268eed4839dec32e1b8ff7dd3c112f9b093c2f"
RESERVE = 495452160
TARGET = 709817


def control():
    path = HERE / MODULE
    check(path.is_file() and not path.is_symlink() and digest(path) == CONTROL,
          "capacity helper drift")
    return path


def evidence(root):
    """Check actual capacity in the same service logs used by the S41 audit."""
    check(root.name in ("Aobs", "Bobs") and not root.is_symlink(), "capacity role")
    logs, pins = [], {}
    for stream in ("stdout", "stderr"):
        path = root / ("server." + stream)
        check(path.is_file() and not path.is_symlink(), "missing capacity log")
        raw = path.read_bytes()
        pins[path.name] = s41.sha(raw)
        logs.append(raw.decode("utf8", errors="replace"))
    text = "\n".join(logs)
    sizes = {int(x.replace(",", "")) for x in re.findall(
        r"NPU KV cache size:\s+([0-9]+(?:,[0-9]{3})*) tokens\b", text)}
    check(len(sizes) == 1 and min(sizes) > 0, "missing or conflicting engine capacity")
    observed = [int(x) for x in re.findall(r"native-capacity-control\s+([0-9]+)\b", text)]
    if root.name == "Aobs":
        check(observed and set(observed) == {RESERVE} and "weave-stream-workspace" not in text,
              "native profile control absent or wrong")
    else:
        check("native-capacity-control" not in text and not (root/"q38_capacity").exists(),
              "candidate contains native control")
    return dict(tokens=sizes.pop(), profile_markers=observed, logs_sha256=pins)


def extend(ordered, previous, binfo):
    """Add exactly one source to the private replay Site. Never change B."""
    stage = ordered.mp.stage
    old_site = stage.__globals__["HERE"]

    class Site:
        def __truediv__(self, name):
            return control() if name == MODULE else old_site / name

    ordered.mp = NS(stage=private(stage, HERE=Site()))
    ordered.binding["capacity46"] = dict(source=B_OWNER, candidate=binfo,
        native_profile_bytes=RESERVE, required_tokens=TARGET, helper_sha256=CONTROL)

    def launch(ctx, root, role, port):
        check(ctx is ordered and role == "Aobs" and ctx.length == 65536
              and ctx.binding["source"] == B_OWNER, "S46 only ordered native Q64")
        control()
        old, tree = previous(ctx, root, role, port)
        plugins = old["spec"]["plugins"]
        extra = dict(key="q38_capacity", module="tw_capacity", files=[MODULE],
                     env={"Q38_CAPACITY_CONTROL": "1"})
        spec = dict(old["spec"], plugins=plugins + [extra])
        pins = dict(old["plugin_hashes"], **{MODULE: CONTROL})
        build = private(base.expected, spec=lambda *_: spec, SOURCES=pins, __file__=__file__)
        fresh, files = build(ctx, root, role, port)
        env = dict(old["plugin_env"], Q38_CAPACITY_CONTROL="1",
                   VLLM_PLUGINS=old["plugin_env"]["VLLM_PLUGINS"]+",q38_capacity")
        check(fresh["plugin_hashes"] == pins and fresh["plugin_env"] == env
              and all(files.get(k) == v for k, v in tree.items())
              and all(old[key] == value for key, value in fresh.items()
                      if key not in ("spec", "plugin_hashes", "plugin_env", "launcher_sha")),
              "non-capacity change to ordered replay")
        plan = dict(old, **fresh)
        plan.update(profile_control_bytes=RESERVE, capacity_target_tokens=TARGET,
                    original_launcher_sha=old["launcher_sha"])
        return plan, files

    return launch


def load(work):
    control()
    api, cache = s41.load(work)
    original = api.view

    def view(ctx, owner, candidate, receipts):
        check(owner.name == B_OWNER, "wrong S41 owner")
        binfo = evidence(owner/"Bobs")
        check(binfo["tokens"] == TARGET, "unexpected S41 B cache size")
        ordered, previous, reader = original(ctx, owner, candidate, receipts)
        launch = extend(ordered, previous, binfo)
        return ordered, launch, private(reader, expected=launch)

    return NS(**dict(vars(api), view=view)), cache


def execute(args):
    check(args.case == "R" and args.candidate is not None and args.candidate.name == B_OWNER,
          "S46 replays only the sealed S41 B owner")
    run = private(s41.execute, load=load, __file__=__file__)
    result = run(args)
    if result is None:
        return
    result.update(native_profile_changed=True, native_free_scheduling=False,
                  profile_control_bytes=RESERVE, capacity_target_tokens=TARGET,
                  capacity_helper_sha256=CONTROL, causal_attribution=False)
    if args.action == "audit":
        b = result["binding"]["capacity46"]["candidate"]
        a = evidence(args.owner/"Aobs")
        matched = a["tokens"] == b["tokens"] == TARGET
        result.update(native_capacity=a, candidate_capacity=b, capacity_match=matched)
        result["gates"]["capacity_exact"] = matched
        result["replay_exact"] = all(result["gates"].values())
    return result


cli = private(s41.cli, execute=execute, __doc__=__doc__)

if __name__ == "__main__":
    cli()

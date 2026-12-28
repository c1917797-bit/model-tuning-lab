"""Deterministic arrival tests using sealed requests and the installed vLLM drain.

No model is loaded. Only the stock Python drain is extracted. Scheduler
counts, ADD message fields, arrival order and engine steps are simulated.
"""
import ast
from collections import Counter, OrderedDict
from hashlib import sha256
import importlib.metadata as md
import json
import logging
from pathlib import Path
import queue
import sys
from types import SimpleNamespace
import zipfile

from impact305 import OLD, STAGES, FINAL, check, digest, manifest, read, eligible, same_head, batch_rows
from intake220 import stats
from proof310 import audit as native_controls
from test_cold305 import load
from test_cut356 import arm_boundary
from test_idle315 import CheckedQueue
from test_intake297 import fixture


CORE = "268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5"
RC4 = "85bcfa975168cb8b04dc86e623ba6b623ebff666eb4abefd179d68069c244df7"
RC7 = "a78b74684a3004555e4d492950b62dc691f38a9bfa4b28bf0d229cc6aab69d53"


def stock(path):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == CORE, "stock EngineCore")
    cls, = (n for n in ast.parse(data).body if isinstance(n, ast.ClassDef)
            and n.name == "EngineCoreProc")
    fn, = (n for n in cls.body if isinstance(n, ast.FunctionDef)
           and n.name == "_process_input_queue")
    ns = dict(logger=logging.getLogger(__name__), DEBUG=logging.DEBUG, queue=queue)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    return ns[fn.name]


def modules(old, new, site):
    check(digest(old) == RC4 and digest(new) == RC7, "wheel hashes")
    with zipfile.ZipFile(old) as z:
        before = load(z.read("q38_weave/intake.py"))
    with zipfile.ZipFile(new) as z:
        items = [n for n in z.namelist() if n.startswith("q38_weave/")]
        check(len(items) == 8 and all((site/n).read_bytes() == z.read(n) for n in items),
              "installed payload")
    sys.path.insert(0, str(site))
    dist, = md.distributions(path=[str(site)])
    ep, = dist.entry_points
    check(ep.group == "vllm.general_plugins" and ep.value == "q38_weave:register" and
          dist.version == "0.2.2rc7" and ep.load().__name__ == "register", "entry")
    from q38_weave import intake
    check(Path(intake.__file__) == site/"q38_weave/intake.py" and
          intake._CORE == before._CORE == CORE, "source binding")
    return before, intake


def factory(module, drain):
    cls = fixture()
    cls._process_input_queue = drain
    module._install(cls, "add")
    return cls


def width(cls, module, pair, when):
    e = cls()
    e.input_queue = q = CheckedQueue()
    e.vllm_config.cache_config.block_size = 896
    e._weave_intake = state = module._Intake()
    a, b = [("add", (SimpleNamespace(num_prompt_tokens=len(ids), prompt_token_ids=ids,
                                     client_index=0), None)) for ids in pair]
    if when == "between":
        hook = arm_boundary(e, a, b)
    e.run(*((a, b) if when == "ready" else (a,)))
    if when == "between":
        check(hook.fired, "unobserved boundary")
    if when == "late":
        q.put_nowait(b)
    first, active = e.states[0]
    check(active == state.cold_activated and len(e.order) == first and
          q.qsize() == 2-first, "first arrival")
    e.run()
    check(e.order == [a, b] and q.empty() and q.blocking == 1 and
          e.states[1] == (2-first, False), "message conservation")
    return first


def probe(engines, pair):
    return [[width(cls, m, pair, t) for t in ("ready", "between", "late")]
            for cls, m in engines]


def audit(l, review, engines):
    check(digest(review) == FINAL, "MMLU seal")
    # Freeze all differing rc2 slots before looking at policy eligibility.
    # The slots are used only for the retrospective cross-tabulation.
    controls = native_controls(l)
    differs = {(r["shard"], ordinal) for r in controls["records"]
               for ordinal in r["first_difference_one_based"]}
    check(len(differs) == controls["reproduced"] == 63, "control coverage")
    root = l.parent/OLD
    profiles = {}
    for k, ref in read(review)["profiles"].items():
        check(ref["indices"] == list(STAGES), "shards")
        total, cold, eligible_changes = Counter(), Counter(), Counter()
        counted = set()
        widths = Counter()
        for i, pin in zip(STAGES, ref["receipts"], strict=True):
            job = (l/"tw200-fill.Sf0MITCl" if i < 20 else
                   root/"tw180-release.PXYluumt" if i <= 95 else l/"tw195-resume.4gXHL2fW")
            part = job/k/f"part-{i:03d}"
            a, b = [read(part/(arm+".score.json")) for arm in "AB"]
            check(manifest(part, [a["owner"], b["owner"]]) == pin, "manifest")
            native = (root if i < 20 else job.parent)/a["owner"]/"native"
            plugin = job.parent/b["owner"]/"candidate"
            history = OrderedDict()
            x = batch_rows(native, i, a["scored"])
            y = batch_rows(plugin, i, b["scored"])
            for p, q in zip(x, y, strict=True):
                f = native/f"batch-{p[0]:05d}"/"REQUEST.json"
                check(digest(f) == p[1] == q[1], "packet")
                prompts = read(f)["prompt"]
                label, rec, lost = stats(p, q)
                check(rec["rows"] == len(prompts), "slots")
                total.update(rec)
                rows = {(i, slot["ordinal"]) for slot in p[4]} & differs if k == "32" else set()
                check(not counted.intersection(rows), "duplicate rc2 slot")
                counted.update(rows)
                if eligible(history, prompts) or not same_head(prompts):
                    continue
                # Both head requests have fewer than 896 tokens, and there
                # was no hot short prefix. No full-block cache can select them.
                result = probe(engines, prompts[:2])
                check(result == [[1,2,1], [1,1,1]], "arrival policy")
                cold.update(rec)
                if rows:
                    eligible_changes[str(i)] += len(rows)
                widths[f'{p[2][0][0]}->{q[2][0][0]}'] += 1
                cold["start_changed_ids"] += rec["changed"] if label.startswith("start") else 0
                cold["start_lost"] += len(lost) if label.startswith("start") else 0
        check(total["packets"] == 439 and total["rows"] == 14042 and
              total["changed"] == 14042-ref["exact"] and
              total["lost"] == len(ref["frozen"]["lost"]) and cold["packets"], "scope")
        check(counted == (differs if k == "32" else set()), "unaccounted rc2 slot")
        profiles[k] = dict(totals=total, historical_cold_head_packets=cold,
                           rc2_changed_identified=len(counted),
                           rc2_changed_in_eligible_packets_by_shard=eligible_changes,
                           original_prefill_counts_A_to_020=widths, cases=cold["packets"]*6)
    check(set(profiles) == {"32", "64"}, "profiles")
    return profiles


def run(l, review, core, old, new, site):
    versions = {k:md.version(k) for k in ("vllm", "vllm-ascend")}
    check(all(v.split("+")[0] == "0.30.0" for v in versions.values()), "versions")
    drain = stock(core)
    engines = [(factory(m, drain), m) for m in modules(old, new, site)]
    profiles = audit(l, review, engines)
    check(not any(n in sys.modules for n in ("torch", "torch_npu", "vllm", "vllm_ascend")),
          "unexpected framework import")
    return dict(core=CORE, parent=RC4, candidate=RC7, source=FINAL, versions=versions,
                arrivals=["ready", "between", "late"], first_width_rc4=[1,2,1],
                first_width_rc7=[1,1,1], profiles=profiles, simulated_queue=True,
                replayed_native_drain=True, actual_arrival_known=False, generated_tokens=0,
                npu=False, accuracy_measured=False, formal=False)


if __name__ == "__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:])), sort_keys=True, allow_nan=False))

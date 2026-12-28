"""Input-based second-step FIFO envelopes on sealed observations, no inference.

Force one initial prompt only in the counterfactual. Evaluate against A and B
independently, retaining non-matching shapes and ambiguous APC histories.
"""
import ast
from collections import Counter, defaultdict
import functools
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

from capacity223 import FINAL, OLD, STAGES, bound, check, digest, manifest, read
from intake220 import batch_rows, stats
from q64_audit import check_list
from pair186 import WHEEL

BLOCK, LIMIT = 896, 8064
REGRADE = "1c05c4cab5da290ecf117595fb6f0057ec4cae2ae009b5b417b5891202f57708"
PINS = {
    "single_type_kv_cache_manager.py": "0233531d85aeced9e57a38c76d83db970519c92902b7e55484390cb2b64985bf",
    "scheduler.py": "c1db45f3bbad3a875dd8638331b8870c4380ac1ab4734265ba5c863833a82884",
    "kv_cache_interface.py": "1cf202f1a44d5bc5c3832b70b41507687ecceea3784e67a4f003bc0210d6eecb",
    "patch_mamba_block_aligned_split.py": "b152fab592743ca26cb45d01f6ad58299ff189c160d93d1335f2052b08622620",
    "patch_kv_cache_coordinator.py": "828169b4c131a6e42f01be91ce87a36fd1b6025d9f6607eb75e68df9dbf17634",
    "patch_mamba_config.py": "65ab1b1d7f634c57060161b61f60b0c2e1675de586c305055e7979cf52671442",
}


def function(path, name, env, owner=None):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == PINS[path.name], "runtime " + path.name)
    root = ast.parse(raw)
    if owner:
        root, = (n for n in root.body if isinstance(n, ast.ClassDef) and n.name == owner)
    fn, = (n for n in root.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), env)
    return env[name]


def runtime(scheduler, kv, patch):
    env = dict(functools=functools, Scheduler=object, Request=object)
    function(kv, "get_mamba_prefill_checkpoint_position", env)
    function(patch.with_name("patch_kv_cache_coordinator.py"), "_skips_eagle_block_drop", env)
    function(patch.with_name("patch_mamba_config.py"), "_get_sparse_index_kpool", env)
    env["_original_mamba_block_aligned_split"] = function(
        scheduler, "_mamba_block_aligned_split", env, "Scheduler")
    reserve = function(scheduler, "_reserve_prefill_lookahead", env, "Scheduler")
    patched = function(patch, "_mamba_block_aligned_split", env)
    manager = kv.parent/"core/single_type_kv_cache_manager.py"
    alloc = function(manager, "get_num_blocks_to_allocate",
                     dict(MambaSpec=object, Sequence=list, KVCacheBlock=object), "MambaManager")
    # Exercise only the early rejection branch. No KV allocation is simulated.
    pool = NS(kv_cache_spec=object(), block_pool=NS(num_gpu_blocks=100),
              cached_blocks_this_step={b"overlap"})
    check(alloc(pool,"probe",0,[NS(block_hash=b"overlap")],0,0,0) == 101, "Mamba guard")
    cfg = NS(cache_config=NS(block_size=BLOCK), scheduler_config=NS(long_prefill_token_threshold=0),
             vllm_config=NS(kv_transfer_config=None, model_config=NS()), num_prefill_lookahead=1,
             mamba_partial_cache_hit=False, mamba_fine_grained_prefix_cache=False,
             mamba_has_prefill_checkpoint_blocks=False, use_eagle=True, use_eagle_block_drop=True,
             max_num_scheduled_tokens=LIMIT, hash_block_size=BLOCK, block_size=BLOCK)

    def chunk(n, start, available):
        check(0 <= start < n and start % BLOCK == 0 and available > 0, "chunk inputs")
        req = NS(num_tokens=n, num_prompt_tokens=n, num_computed_tokens=start,
                 shared_prefix_boundary=0)
        rows = patched(cfg, req, min(n-start, available))
        check(cfg.use_eagle and cfg.use_eagle_block_drop, "Ascend wrapper did not restore flags")
        return reserve(cfg, req, start, rows)

    check(chunk(1000,0,LIMIT) == BLOCK and chunk(1000,BLOCK,104) == 104 and
          chunk(415,0,414) == 0 and chunk(1900,0,LIMIT) == 1792, "alignment contract")
    return chunk


def prefix_lengths(prompts, prior):
    """No eviction. Distinguish older packets, first ADD and earlier same-step hits."""
    earlier = set()
    sizes = [len(t) for t in prompts]
    check(1 < len(sizes) <= 32 and min(sizes) > 1, "batch width")
    before, first, rolling = [], [], []
    head = set()
    for i, ids in enumerate(prompts):
        keys = [tuple(ids[:end]) for end in range(BLOCK, len(ids), BLOCK)]
        a = max((len(t) for t in keys if t in prior), default=0)
        b = max([a]+[len(t) for t in keys if t in head])
        c = max([b]+[len(t) for t in keys if t in earlier])
        before.append(a)
        first.append(b)
        rolling.append(c)
        if i == 0:
            head.update(keys)
        earlier.update(keys)
    prior.update(earlier)
    return sizes, before, first, rolling


def envelope(sizes, hits, chunk, stop=None):
    """Assume one ADD initially, then all remaining work ready. No historic outputs."""
    check(len(sizes) == len(hits) > 1, "prefix count")
    r = chunk(sizes[0], hits[0], LIMIT)
    check(r > 0, "empty first step")
    used = hits[0]+r
    pending = used < sizes[0]
    rows = chunk(sizes[0], used, LIMIT) if pending else 0
    decode = 0 if pending else 2
    shape = [(int(pending), rows, int(not pending), decode)]
    for i, (size, hit) in enumerate(zip(sizes[1:], hits[1:], strict=True), 1):
        if i == stop:
            break
        remaining = LIMIT-rows-decode
        if not remaining:
            break
        if size-hit == 1 and not shape[-1][0]:
            return None  # may pad a new decode request
        inc = chunk(size, hit, remaining)
        if not inc:
            break
        check(0 < inc <= remaining, "row budget")
        rows += inc
        shape.append((shape[-1][0]+1, rows, int(not pending), decode))
    return (1, r, 0, 0), shape


def barrier(prompts, sizes, first, rolling, chunk):
    """The first newly reusable boundary in step two must have a producer.

    Only consider the first collision. A short budget can stop the FIFO before
    it reaches that slot. The block hash is inferred from exact prefix equality.
    """
    initial = envelope(sizes, first, chunk)
    if not initial:
        return None
    shape = initial[1]
    emitted = set()
    for i in range(1, len(shape)):
        if first[i] < rolling[i]:
            key = tuple(prompts[i][:rolling[i]])
            if key in emitted:
                return i
            return None
        end = first[i]+shape[i][1]-shape[i-1][1]
        if end > first[i] and end % BLOCK == 0:
            emitted.add(tuple(prompts[i][:end]))
    return None


def side(frame, plan):
    if not plan or len(frame[2]) < 2:
        return "unknown"
    first, possible = plan
    if tuple(frame[2][0]) != first:
        return "multi" if frame[2][0][0] != 1 else "unknown"
    step = tuple(frame[2][1])
    if step not in possible:
        return "unknown"
    return "full" if step == possible[-1] else "short"


def classify(prompts, prior, a, b, chunk):
    sizes, before, first, rolling = prefix_lengths(prompts, prior)
    check(a[0] == b[0] and a[1] == b[1], "packet pairing")
    stop = barrier(prompts, sizes, first, rolling, chunk)
    plan = envelope(sizes, first, chunk, stop)
    flags = [side(x,plan) for x in (a,b)]
    gap_ok = all(x[3] == sum(rolling) for x in (a,b))
    # If even the first excluded request cannot reuse a prefix, a discrepancy
    # strictly later in the packet cannot change this two-step calculation.
    beyond = bool(plan and not any(rolling[:len(plan[1])+1]))
    if not gap_ok and not beyond:
        flags = ["gap_unknown"]*2
    if not stop and first != rolling and envelope(sizes, rolling, chunk) != plan:
        flags = ["same_step_sensitive"]*2
    prior_known = all(bound(sizes, x[2], x[3]) for x in (a,b))
    if prior_known:
        old = [bound(sizes, x[2], x[3]) for x in (a,b)]
        check(flags == ["full" if v["capacity"] == v["observed"] else "short" for v in old],
              "S223 contradiction")
    return dict(case="/".join(flags), old=prior_known, predicted=plan[-1][-1] if plan else None,
                stop=stop, gap_ok=gap_ok, first_pending=bool(plan and plan[1][0][0]),
                savings=list(map(sum, (before,first,rolling))), observed=[x[3] for x in (a,b)])


def inspect(l, review, regrade, chunk):
    check(digest(review) == FINAL, "MMLU seal")
    check(digest(regrade) == REGRADE, "expanded regrade seal")
    profiles = {}
    for key, ref in read(review)["profiles"].items():
        check(ref["indices"] == list(STAGES), "stages")
        cases, new, gaps = defaultdict(Counter), defaultdict(Counter), Counter()
        changes, lost_cases = [], []
        explicit = set(read(regrade)["profiles"][key]["literal_transitions"]["correct_to_wrong"])
        check(len(explicit) == 9, "expanded regression coverage")
        flags = []
        for i, pin in zip(STAGES, ref["receipts"], strict=True):
            old = l.parent/OLD
            job = (l/"tw200-fill.Sf0MITCl" if i < 20 else old/"tw180-release.PXYluumt"
                   if i <= 95 else l/"tw195-resume.4gXHL2fW")
            part = job/key/f"part-{i:03d}"
            a, b = [read(part/(arm+".score.json")) for arm in "AB"]
            check(b["wheel"] == WHEEL and manifest(part, [a["owner"],b["owner"]]) == pin,
                  "source receipt")
            roots = [(old if i < 20 else job.parent)/a["owner"]/"native",
                     job.parent/b["owner"]/"candidate"]
            for root in roots:
                check_list(root.parent, part/(root.parent.name+".evidence"), full=True)
            packets = [batch_rows(root,i,s["scored"]) for root,s in zip(roots,[a,b],strict=True)]
            prior = set()
            for u, v in zip(*packets, strict=True):
                path = roots[0]/f"batch-{u[0]:05d}"/"REQUEST.json"
                check(digest(path) == u[1] == v[1], "request")
                prompts = read(path)["prompt"]
                pred = classify(prompts, prior, u, v, chunk)
                label, rec, lost = stats(u, v)
                check(rec["rows"] == len(prompts), "slots")
                tag = pred["case"]
                aux = [x["ordinal"] for x in u[4] if x["ordinal"] in explicit]
                rec["literal_explicit"] = len(aux)
                rec["pending_first"] = int(pred["first_pending"])
                rec["boundary"] = int(pred["stop"] is not None)
                if pred["stop"] or not pred["gap_ok"]:
                    flags.append(dict(first=u[0], candidate_slot=pred["stop"],
                                      total_gap_confirmed=pred["gap_ok"], prediction=pred["predicted"],
                                      actual=[x[2][1] for x in (u,v)]))
                cases[tag].update(rec)
                if not pred["old"]:
                    new[tag].update(rec)
                for name, value in zip(("prior","first","rolling"), pred["savings"], strict=True):
                    gaps[name] += int(pred["observed"] == [value]*2)
                if lost:
                    lost_cases.append(dict(index=i, first=u[0], ids=lost, case=tag, change=label,
                                           prediction=pred["predicted"],
                                           actual=[x[2][1] for x in (u,v)]))
                if "unknown" in tag or "sensitive" in tag:
                    changes.append(dict(index=i, first=u[0], case=tag, changed=rec["changed"],
                                        savings=pred["savings"], observed=pred["observed"],
                                        prediction=pred["predicted"], actual=[x[2][:2] for x in (u,v)]))
        total = sum(cases.values(), Counter())
        check(total["packets"] == 439 and total["rows"] == 14042 and
              total["changed"] == 14042-ref["exact"] and
              total["lost"] == len(ref["frozen"]["lost"]) and total["literal_explicit"] == len(explicit),
              "coverage")
        profiles[key] = dict(cases=cases, beyond_S223=new, total=total,
                             gap_matches=gaps, unresolved=changes, losses=lost_cases, exceptions=flags)
    return dict(profiles=profiles, wheel=WHEEL, report=FINAL, pins=PINS, formal=False,
                known_arrival_times=False, new_inference=False, credit_as_accuracy=False)


if __name__ == "__main__":
    l, ref, regrade, *paths = map(Path, sys.argv[1:])
    print(json.dumps(inspect(l, ref, regrade, runtime(*paths)), sort_keys=True, allow_nan=False))

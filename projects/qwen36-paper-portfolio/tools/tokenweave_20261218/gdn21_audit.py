"""Audit GDN alongside the existing ALT live audits. Never promote timing to correctness."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PATTERN = (r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
           r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time:")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    check(not path.is_symlink() and path.is_file(), "not a regular file")
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def engine(b):
    log = "\n".join((b/f"server.{k}").read_text(errors="replace") for k in ("stdout","stderr"))
    frames = []
    previous = None
    for hit in re.findall(PATTERN,log):
        i,p,c,d,g = map(int,hit)
        check(previous is None or i==previous+1, "engine iteration gap")
        previous = i
        check(0<p+d<=32 and 0<c+g<=8064 and bool(p)==bool(c) and bool(d)==bool(g)
              and d<=g, f"invalid engine iteration {i}")
        # A reissued prompt can be logged entirely as generation. Its draft
        # count must come from the scheduler, not from g-d in that case.
        if not p and g<=2*d:
            continue
        check(c>2*p or g>2*d, f"ambiguous prefill at iteration {i}")
        frames.append((i,p+d,c+g,g-d if g<=2*d else None))
    check(frames,"no engine prefill")
    return frames


def coverage(frames,steps,verify):
    check(len(frames)==len(steps), f"prefill gap engine={len(frames)} worker={len(steps)}")
    mixed = []
    widths = []
    for (i,count,n,spec),r in zip(frames,steps):
        draft = r["spec"]
        check((r["requests"],r["scheduled"],r["taken"])==(count,n,48) and
              type(draft) is int and 0<=draft<count and (spec is None or draft==spec),
              f"GDN coverage mismatch at {i}")
        qrows = n-2*draft
        check(qrows>2 and (r["q"]==[1,qrows,4,128] and r["v"]==[1,qrows,12,128]
                            if verify else r["qrows"]==qrows), f"GDN width mismatch at {i}")
        widths.append(qrows)
        if draft:
            mixed.append((count,n,qrows))
    check(mixed, "no speculative mixed frames")
    info = dict(steps_per_rank=len(steps), mixed_per_rank=len(mixed),
                q_rows=sorted(set(widths)), mixed_q_rows=sorted({x[2] for x in mixed}),
                calls_per_rank=len(steps)*48, checked_calls=4*48*len(steps) if verify else 0,
                generation_replays=[i for i,_,_,s in frames if s is None])
    return info,mixed[0]


def inspect_gdn(b,pins,mode):
    check(mode in ("verify","measure"),"GDN mode")
    verify = mode=="verify"
    root = b/"q38_weave"/"gdn21"
    manifest = HERE/"LEAN_VARIANT.json"
    files = read(manifest)["files"]
    for k in ("gdn_prefill_probe.py","gdn_candidate.py"):
        check(digest(HERE/k)==pins[k]==digest(b/"site"/k)==files[k],"GDN deployment")
    for k in ("gdn21_original.py","gdn21_audit.py"):
        check(digest(HERE/k)==files[k],"GDN audit source drift")
    from gdn_prefill_probe import PINS
    import gdn21_original
    check(Path(gdn21_original.__file__).resolve()==HERE/"gdn21_original.py"
          and Path(sys.modules["gdn_prefill_probe"].__file__).resolve()==HERE/"gdn_prefill_probe.py",
          "wrong GDN auditor or layout")
    paths = [root/(f"gdn-prefill-{i}.jsonl" if verify else f"gdn-candidate-{i}.json")
             for i in range(4)]
    traces = paths if verify else paths+[p.with_suffix(".jsonl") for p in paths]
    check(not root.is_symlink() and set(traces)==set(root.iterdir()),"wrong GDN receipt set")
    hashes = {p.name:digest(p) for p in traces}
    proof = {}
    if verify:
        proof = gdn21_original.audit(root,"verify",pins["gdn_prefill_probe.py"])
        check(proof["full_adapter_check"] and proof["every"]==1, "incomplete GDN verification")
    frames = engine(b)
    identities = set()
    ref = None
    for i,path in enumerate(paths):
        head = next(rows(root.parent/f"rank-{i}.jsonl"))
        if verify:
            data = rows(path)
            rec = next(data)
            # Original audit checks every pair and equality across all ranks.
            steps = [r for r in data if r["event"]=="step"]
        else:
            rec = read(path)
            steps = list(rows(path.with_suffix(".jsonl")))
        check(rec["pid"]==head["pid"] and type(rec["pid"]) is int and rec["pid"]>0
              and rec["rank"]==head["rank"]==i and head["buffers"]==6
              and head["restore"]=="select" and head["verify"] is verify,
              "GDN and weave rank/worker/workspace mismatch")
        identities.add(rec["pid"])
        meta = [(r["requests"],r["scheduled"],r["spec"]) for r in steps]
        if ref is None:
            ref = (rec["native"],meta)
        check(ref==(rec["native"],meta), "GDN native or TP4 steps drift")
        info,(count,n,q) = coverage(frames,steps,verify)
        if not verify:
            check(rec["event"]=="first_returned_step" and rec["head_first"] is True
                  and rec["split"] is False and rec["split_proof"] is None
                  and rec["plugin"]==pins["gdn_candidate.py"]
                  and rec["layout"]==pins["gdn_prefill_probe.py"]
                  and rec["requests"]==count and rec["scheduled"]==n
                  and rec["q"]==[1,q,4,128] and rec["v"]==[1,q,12,128]
                  and rec["state"][1:]==[12,128,128] and rec["state"][0]>0
                  and rec["output_dtype"]=="torch.bfloat16" and rec["state_dtype"]=="torch.float32",
                  "GDN timing first mixed receipt")
    native = ref[0]
    check(len(identities)==4 and native["norm"] in PINS["norm"] and
          all(native[k]==PINS[k] for k in ("gdn","device_op")), "GDN worker or native identity")
    return dict(mode=mode,full_adapter_check=verify,native=native,trace_sha256=hashes,
                manifest_sha256=digest(manifest),formal_comparison=False,
                adapter_pairs=proof.get("ranks"),**info)


def scope(report,mode):
    check(report["mode"]==mode, "expected "+mode)
    if "workers" in report:
        w = report["workers"]
        tw = report["B"]["selected_rows"]
        steps = report["B"]["eligible_steps"]
        checks = w["same_input_boundary_checks"]
        pins, exact = report["plugin_hashes"], report["measured_exact"]
        length = 65536
    else:
        w = report
        tw, steps, checks = w["selected_rows"],w["eligible_steps"],w["boundary_checks"]
        pins, exact = w["pins"],w["measured_http_exact"]
        length = 32768
    gd = w["gdn21"]
    verify = mode=="verify"
    check(steps>0 and tw and checks==(steps*4*189 if verify else 0)
          and gd["full_adapter_check"] is verify and gd["mode"]==mode
          and gd["calls_per_rank"]==gd["steps_per_rank"]*48>0
          and gd["checked_calls"]==(4*gd["calls_per_rank"] if verify else 0)
          and gd["mixed_per_rank"]>0 and gd["q_rows"] and gd["mixed_q_rows"]
          and gd["manifest_sha256"]==digest(HERE/"LEAN_VARIANT.json")
          and all(digest(HERE/name)==pin for name,pin in pins.items())
          and 0<=exact<=32, "incomplete verification or deployment drift")
    return (length,pins,gd["native"]),exact,{
        "tw":set(map(int,tw)), "gdn":set(gd["q_rows"]), "gdn_mixed":set(gd["mixed_q_rows"])}


def compare(v,m):
    left,a,verified = scope(v,"verify")
    right,b,measured = scope(m,"measure")
    check(left==right and v["owner"]!=m["owner"], "different workload or code")
    if left[0]==65536:
        check(m["verification"]["owner"]==v["owner"] and
              m["verification"]["manifest_sha256"]==v["manifest_sha256"],"wrong Q64 verify owner")
    missing = {k:sorted(measured[k]-verified[k]) for k in measured}
    return dict(length=left[0],verified_owner=v["owner"],measured_owner=m["owner"],
                uncovered_rows=missing,all_row_widths_verified=not any(missing.values()),
                free_verify_exact=a,free_measure_exact=b,free_measured_requests_exact=a==b==32,
                formal_comparison=False)


if __name__=="__main__":
    result = compare(read(Path(sys.argv[1])),read(Path(sys.argv[2])))
    print(json.dumps(result,sort_keys=True))
    if not result["all_row_widths_verified"] or not result["free_measured_requests_exact"]:
        raise SystemExit(2)

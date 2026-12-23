"""Independent owner-local audit of S79 GDN event timing and private captures.

python3 -B read79.py /absolute/path/to/tw79-fla.XXXXXXXX/Bobs
Check inventory_sha256 against state79's sealed inventory. Only aggregate
timing, geometry counts and whole-file receipt digests leave this process.
This is not HTTP/numerical admission, GPU utilization or a formal wall time.
"""
from collections import Counter
from hashlib import sha256
import json
from math import fsum, isfinite, prod
import os
from pathlib import Path
import re
import sys

LENGTH = 32768
OBS = "5653e734a10bb69d6a7326a0d466ebfba71f31d9036afd0c479dd48027ba824d"
STATE = "00ad70acb5c567014092df42daf9ebc167832cb9963ac8101ce499cdaf653555"
EXT = "bc351e9530d73382aec64b71be16568bd0f13de0ebcbcb3b67432d4b3383b4d9"
PARENT = "8bb7bdc2ac9d59e54a1a244242956fbd2f1067acd506613f35c03e93b0e0d28d"
GROUPS = ("tail","mixed")
RANKS = range(4)
EVENT = set("step group occurrence rank pid widths queries saved layout forward_us us".split())
CACHE = set("step layout mode replay page slots shared_bases active_bytes sequence metadata_groups channels states".split())
TENSORS = ("q","k","v","g","beta","initial_state","out","last")


class AuditError(ValueError):
    """Only fixed diagnostics, no input fields, paths or private content."""


def need(ok, reason):
    if not ok:
        raise AuditError(reason)


def _unique(items):
    result = dict(items)
    need(len(result)==len(items), "duplicate JSON key")
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=_unique)


def pin(s):
    return isinstance(s,str) and re.fullmatch("[a-f0-9]{64}",s) is not None


def ints(xs):
    return isinstance(xs,list) and all(type(x) is int for x in xs)


def sha(raw):
    return sha256(raw).hexdigest()


def file_sha(path):
    h = sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(1<<20), b""):
            h.update(buf)
    return h.hexdigest()


class Evidence:
    def __init__(self, path):
        root = Path(path).absolute()
        owner = root.parent
        need(root.resolve(strict=True)==root and root.name=="Bobs" and
             re.fullmatch(r"tw79-fla\.[a-zA-Z0-9]{8}",owner.name), "S79 root")
        self.root = root
        self.hashes = {}
        # Reproduce free42.inventory exactly, including files outside MAIN's
        # own SHA256SUMS. Hash binary payloads once without loading tensors.
        need(not (owner/"exit_code").is_symlink() and (owner/"exit_code").is_file()
             and (owner/"exit_code").read_bytes().strip()==b"0","unfinished MAIN")
        h = sha256()
        for path in sorted(owner.rglob("*")):
            name = path.relative_to(owner).as_posix()
            need(not path.is_symlink() and "\n" not in name and "\\" not in name,
                 "unsafe evidence path")
            if path.is_file():
                value = self.hashes[path] = file_sha(path)
                h.update(f"{value}  ./{name}\n".encode())
        self.inventory = h.hexdigest()
        manifest = owner/"SHA256SUMS"
        found = set()
        for line in self.raw(manifest).decode().splitlines():
            m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)",line)
            need(m is not None, "MAIN manifest format")
            p = owner/m[2]
            need(p not in found and self.hashes.get(p)==m[1], "MAIN manifest drift")
            found.add(p)
        need(found and self.raw(owner/"exit_code").strip()==b"0", "MAIN receipt")
        self.main = self.hashes[manifest]
        plan = decode(self.raw(root/"ENTRY_PLAN.json"))
        source = self.raw(root/"site"/"tw_observe.py")
        self.source = sha(source)
        env = plan["plugin_env"]
        need(plan["arm"]=="Bobs" and plan["diagnostic_only"] is True and
             plan["formal_comparison"] is False and plan["simultaneous"] is True and
             plan["free_admission"] is True and plan["schedule"]=="free" and
             env["Q38_OBSERVE_LENGTH"]=="32768" and env["Q38_WEAVE_MODE"]=="measure"
             and env["Q38_WEAVE_DIR"] and env["Q38_OBSERVE"], "Q32 entry")
        need(self.source==plan["plugin_hashes"]["tw_observe.py"] and
             sha(source[-17462:])==EXT and plan["sources41"]["cache41_probe.py"]==PARENT
             and plan["sources42"]["observe79.py"]==OBS and plan["sources42"]["state79.py"]==STATE,
             "S79 observer binding")
        need({p.name for p in root.glob("private79-*")}=={f"private79-r{r}" for r in RANKS},
             "rank directory inventory")
        for folder, label in (("q38_observe","sample"),("q38_cache41","rank")):
            need({x.name for x in (root/folder).iterdir()}=={f"{label}-{r}.jsonl" for r in RANKS},
                 "trace inventory")

    def raw(self, p):
        need(p in self.hashes,"missing evidence")
        raw = p.read_bytes()
        need(sha(raw)==self.hashes[p],"changed evidence")
        return raw

    def lines(self,p):
        raw = self.raw(p)
        need(raw.endswith(b"\n"),"truncated log")
        return [decode(line) for line in raw.splitlines()]


def private(p):
    need(p.is_dir() and not p.is_symlink() and
         (os.name!="posix" or (p.stat().st_uid==os.getuid() and not p.stat().st_mode & 0o077)),
         "unsealed private directory")
    for item in p.iterdir():
        need(not item.is_symlink() and (not item.is_file() or item.stat().st_nlink==1),
             "linked private capture")


def shapes(n,seqs):
    return dict(q=[1,n,4,128],k=[1,n,4,128],v=[1,n,12,128],
                g=[1,n,12],beta=[1,n,12],initial_state=[seqs,12,128,128],
                out=[1,n,12,128],last=[seqs,12,128,128])


def sample(e, folder, receipt, step, index, lens):
    need(set(receipt)=={"name","sha256"} and receipt["name"]==f"s{step}-f{index}",
         "saved call identity")
    sub = folder/receipt["name"]
    private(sub)
    need({p.name for p in sub.iterdir()}=={"meta.json"}|{k+".bin" for k in TENSORS},
         "sample file inventory")
    raw = e.raw(sub/"meta.json")
    need(sha(raw)==receipt["sha256"],"metadata digest")
    doc = decode(raw)
    need(set(doc)==set(TENSORS)|{"scale","cu","chunks","keep"} and
         type(doc["scale"]) is float and abs(doc["scale"]-128**-.5)<1e-8,
         "FLA metadata or scale")
    cu = [0]
    for width in lens:
        cu.append(cu[-1]+width)
    chunks = [[i,j] for i,width in enumerate(lens) for j in range((width+63)//64)]
    flat = [x for row in chunks for x in row]
    original = doc["chunks"]
    need(ints(doc["cu"]) and doc["cu"]==cu and doc["keep"] is None and
         ((ints(original) and original==flat) or
          (original==chunks and all(ints(pair) for pair in original))), "packed segments")
    total = 0
    signature = []
    for key, shape in shapes(cu[-1],len(lens)).items():
        item = doc[key]
        fp32 = key in ("g","initial_state","last")
        dtype = "torch.float32" if fp32 else "torch.bfloat16"
        size = prod(shape)*(4 if fp32 else 2)
        need(set(item)=={"dtype","shape","stride","bytes","sha256"} and
             item["dtype"]==dtype and ints(item["shape"]) and item["shape"]==shape and
             type(item["bytes"]) is int and item["bytes"]==size, "tensor ABI "+key)
        stride = item["stride"]
        need(ints(stride) and len(stride)==len(shape) and min(stride)>=0 and
             all(s>0 for s,n in zip(stride,shape) if n>1), "tensor stride "+key)
        path = sub/(key+".bin")
        need(path in e.hashes and path.stat().st_size==size and e.hashes[path]==item["sha256"],
             "tensor byte count or digest "+key)
        total += size
        signature.append(tuple(stride))
    return total, signature


def cache(rec, frame, step, rank):
    rows = frame["rows"]
    need(type(frame["rank"]) is int and frame["rank"]==rank and
         type(frame["step"]) is int and frame["step"]==step and
         0<len(rows)<=32 and len({r[0] for r in rows})==len(rows), "sample continuity")
    for key,p,q,draft in rows:
        need(pin(key) and ints([p,q,draft]) and p>=0 and q>0 and draft in (0,1)
             and ((p<LENGTH and p+q<=LENGTH and draft==0) or
                  (LENGTH<=p<LENGTH+512 and q==1+draft)), "sample geometry")
    layout = sha(json.dumps([r[:3] for r in rows],separators=(",",":")).encode())
    need(set(rec)==CACHE and type(rec["step"]) is int and rec["step"]==step and
         rec["layout"]==layout and type(rec["replay"]) is int and
         (rec["mode"],rec["replay"]) in (("FULL",1),("NONE",0)), "cache layout or replay")
    need(len(rec["sequence"])==len(rows) and pin(rec["slots"]) and rec["channels"]==2560 and
         rec["page"] in (64,128,256,512,896) and type(rec["shared_bases"]) is int
         and 0<=rec["shared_bases"]<128, "cache inventory")
    depths, plain, used = [], [], set()
    for (_,p,q,_),(ids,depth) in zip(rows,rec["sequence"]):
        width = 1 if p<LENGTH else q
        need(ints(ids) and len(ids)==len(set(ids))==width and min(ids)>0 and
             not used.intersection(ids) and type(depth) is int and depth in (0,1,2)
             and (p>=LENGTH if depth else width==1), "cache sequence")
        used.update(ids)
        depths.append(depth)
        if not depth:
            plain.append(q)
    kv = sum(row[2] for row in rows)
    need(kv<=8064 and len(rec["states"])==128 and ints(rec["metadata_groups"]) and
         len(rec["metadata_groups"])==64,"cache layer count")
    sizes = dict(k=kv*512,v=kv*512,ssm=len(used)*786432,conv=(len(used)+2*len(rows))*5120)
    total = 0
    seen = {}
    for layer,g in enumerate(rec["metadata_groups"]):
        attn = layer%4==3
        need(0<=g<=len(seen) and seen.setdefault(g,attn)==attn,"cache metadata map")
        for j,key in enumerate(("k","v") if attn else ("ssm","conv")):
            i,field,n,h = rec["states"][layer*2+j]
            need(ints([i,n]) and i==layer and key==field and n==sizes[key] and pin(h),
                 "cache state bytes")
            total += n
    need(type(rec["active_bytes"]) is int and total==rec["active_bytes"],"active byte total")
    return layout,rec["mode"],depths,plain


def select(rows, mode, seen):
    if mode!="NONE":
        return None
    widths = [r[2] for r in rows]
    if all(p>=LENGTH for _,p,_,_ in rows) and set(widths)=={1,2}:
        group = "tail"
    elif max(widths)>256 and min(widths)<=2 and any(p>=LENGTH for _,p,_,_ in rows):
        group = "mixed"
    else:
        return None
    seen[group] += 1
    n = seen[group]
    if group=="mixed" and n not in (8,40):
        return None
    return group,n


def duration(x):
    return type(x) in (float,int) and isfinite(x) and x>0


def event(e,folder,line,expected):
    step,rank,pid,layout,widths,plain,group,n = expected
    need(set(line)==EVENT and ints([line[k] for k in ("step","rank","pid","occurrence")])
         and (line["step"],line["rank"],line["pid"],line["group"],line["occurrence"])==
             (step,rank,pid,group,n) and line["layout"]==layout and
         ints(line["widths"]) and line["widths"]==widths, "event vs cache")
    qs,times,fw = line["queries"],line["us"],line["forward_us"]
    need(ints(qs) and isinstance(times,list) and len(times)==len(qs) and
         all(duration(x) for x in times) and duration(fw) and fsum(times)<=fw,
         "FLA or forward event times")
    # Plain decode may consume an initial run of width-one rows via the
    # separate native recurrent kernel. The remaining suffix enters FLA.
    need((len(qs)==48 and min(qs)>0 and len(set(qs))==1) or
         (not qs and group=="tail"), "FLA call coverage")
    tokens = qs[0] if qs else 0
    skip = sum(plain)-tokens
    need(0<=skip<=len(plain) and plain[:skip]==[1]*skip,"FLA vs non-spec rows")
    lens = plain[skip:]
    trace = group=="mixed" or n in (1,2,9)
    saved = line["saved"]
    need(isinstance(saved,list) and len(saved)==(min(4,len(qs)) if trace else 0),
         "capture coverage")
    size = 0
    sig = []
    for i,rec in enumerate(saved):
        count,signature = sample(e,folder,rec,step,i,lens)
        sig.append(signature)
        size += count
    need(not sig or all(s==sig[0] for s in sig), "call stride disagreement")
    return dict(step=step,group=group,occurrence=n,requests=len(widths),rows=sum(widths),
                requested_capture=trace,fla_calls=len(qs),query_rows_per_call=tokens,
                samples=len(saved),sample_bytes=size),sig,fsum(times),fw


def progress(frames):
    # Check completed logical request slots on rank zero. HTTP and token
    # equality remain the separate state79 audit's responsibility.
    cursors,outputs = {},Counter()
    for f in frames:
        rows, results = f["rows"],f["results"]
        need(isinstance(results,list) and len(results)==len(rows),"sampler result count")
        for (key,start,q,draft),ans in zip(rows,results):
            if key not in cursors:
                cursors[key] = 16128 if cursors else 0
            got = ans[0]
            need(type(got) is int and 1<=got<=1+draft and outputs[key]<512 and
                 start==cursors[key],"Q32 APC or progress")
            if start<LENGTH:
                cursors[key] += q
                if cursors[key]<LENGTH:
                    continue
            outputs[key] = min(512,outputs[key]+got)
            cursors[key] = LENGTH+outputs[key]-1
    need(len(cursors)==len(outputs)==34 and set(outputs.values())=={512}, "Q32 coverage")


def worker(e, rank):
    root = e.root
    folder = root/f"private79-r{rank}"
    private(folder)
    log = folder/"events.jsonl"
    samples = root/"q38_observe"/f"sample-{rank}.jsonl"
    records = root/"q38_cache41"/f"rank-{rank}.jsonl"
    head,*cache_rows = e.lines(records)
    sampler,*frames = e.lines(samples)
    lines = e.lines(log)
    pid = head["pid"]
    base = dict(rank=rank,logical=rank,physical=rank+2,length=LENGTH,pid=pid,source=e.source)
    expected = dict(base,schema=41,candidate=True)
    need(type(pid) is int and pid>0 and head==expected and
         all(type(head[k]) is type(v) for k,v in expected.items()) and
         all(sampler[k]==v and type(sampler[k]) is type(v) for k,v in base.items()),
         "worker identity")
    need(len(cache_rows)==len(frames)>0,"sampler/cache step count")
    names = {log.name}
    events,contexts = [],[]
    seen = Counter()
    for i,(rec,frame) in enumerate(zip(cache_rows,frames),1):
        ctx = cache(rec,frame,i,rank)
        contexts.append(ctx)
        need(not rank or frame["results"] is None,"rank sampler role")
        choice = select(frame["rows"],ctx[1],seen)
        if not choice:
            continue
        need(len(events)<len(lines),"missing selected event")
        line = lines[len(events)]
        widths = [r[2] for r in frame["rows"]]
        events.append(event(e,folder,line,(i,rank,pid,ctx[0],widths,ctx[3],*choice)))
        names.update(rec["name"] for rec in line["saved"])
    need(len(events)==len(lines) and {p.name for p in folder.iterdir()}==names,
         "extra event or raw capture")
    need(seen["mixed"]>=40 and seen["tail"]>0,"missing diagnostic groups")
    if not rank:
        progress(frames)
    return dict(pid=pid,contexts=contexts,events=events,seen=seen,
                receipt=dict(rank=rank,cache_sha256=e.hashes[records],
                             events_sha256=e.hashes[log],sampler_sha256=e.hashes[samples]))


def report_step(points):
    base,sig,_,_ = points[0]
    need(len(points)==4 and all(b==base and s==sig for b,s,t,f in points),
         "rank call or capture mismatch")
    fla = [x[2] for x in points]
    measured = not base["samples"]
    forward = [x[3] for x in points] if measured else None
    slow = [r for r in RANKS if fla[r]==max(fla)] if base["fla_calls"] else []
    slow_fw = [r for r in RANKS if forward[r]==max(forward)] if measured else []
    pct = [100*fla[r]/forward[r] for r in RANKS] if measured else None
    return dict(base,raw_written=not measured,forward_usable=measured,
                fla_us_by_rank=fla,slowest_fla_ranks=slow,max_fla_us=max(fla),
                forward_us_by_rank=forward,slowest_forward_ranks=slow_fw,
                same_rank_fla_pct=pct,
                slowest_fla_same_rank_pct=[pct[r] for r in slow] if measured else None)


def totals(rows):
    by_rank = [fsum(x["fla_us_by_rank"][r] for x in rows) for r in RANKS]
    valid = bool(rows) and all(x["forward_usable"] for x in rows)
    forwards = ([fsum(x["forward_us_by_rank"][r] for x in rows) for r in RANKS]
                if valid else None)
    calls = sum(x["fla_calls"] for x in rows)
    return dict(steps=len(rows),calls_per_rank=calls,tp4_calls=4*calls,
                zero_call_steps=sum(not x["fla_calls"] for x in rows),
                samples_per_rank=sum(x["samples"] for x in rows),
                bytes_per_rank=sum(x["sample_bytes"] for x in rows),
                fla_us_by_rank=by_rank, sum_step_max_fla_us=fsum(x["max_fla_us"] for x in rows),
                forward_us_by_rank=forwards,
                same_rank_fla_pct=[100*by_rank[r]/forwards[r] for r in RANKS] if valid else None)


def audit(path):
    e = Evidence(path)
    ranks = [worker(e,r) for r in RANKS]
    base = ranks[0]
    need(len({x["pid"] for x in ranks})==4 and
         all(x["contexts"]==base["contexts"] and x["seen"]==base["seen"] and
             len(x["events"])==len(base["events"]) for x in ranks), "rank timing context")
    steps = [report_step(points) for points in zip(*(x["events"] for x in ranks))]
    result = dict(ok=True,owner=e.root.parent.name,inventory_sha256=e.inventory,
                  main_sha256=e.main,receipts=[x["receipt"] for x in ranks],
                  cache_steps_per_rank=len(base["contexts"]),diagnostic_only=True,
                  formal=False,numerical_gate_passed=False,throughput_claim=False,
                  note="Ranks 0..3. FLA sums are per-stream event intervals. "
                       "Per-step maxima do not measure exposed critical time. "
                       "Raw writes exclude forward time and shares. No extrapolation.")
    for group in GROUPS:
        rows = [x for x in steps if x["group"]==group]
        result[group] = dict(eligible_steps=base["seen"][group],all_observed=totals(rows),
                            with_raw=totals([x for x in rows if x["raw_written"]]),
                            without_raw=totals([x for x in rows if not x["raw_written"]]),
                            steps=rows)
    return result


def read(path):
    try:
        return audit(path)
    except AuditError:
        raise
    except (OSError,ValueError,TypeError,KeyError,AttributeError,IndexError,OverflowError) as exc:
        raise AuditError("invalid or incomplete private evidence") from exc


if __name__=="__main__":
    try:
        need(len(sys.argv)==2,"one Bobs directory required")
        print(json.dumps(read(sys.argv[1]),sort_keys=True,allow_nan=False))
    except AuditError as exc:
        print(json.dumps(dict(ok=False,formal=False,error=str(exc))))
        sys.exit(1)

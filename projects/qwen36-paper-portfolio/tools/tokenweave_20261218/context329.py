"""Audit raw same-packet prompt collisions; infer geometry only for unambiguous FIFO sums."""
from collections import Counter, defaultdict
from itertools import combinations, zip_longest
from pathlib import Path
import json
import sys

from capacity223 import FINAL, OLD, STAGES, manifest
from duplicate328 import observation
from intake220 import batch_rows
from proof310 import answers, read, need
from q64_audit import check_list, digest
from roll187 import interval
from split312 import classes_from, profile, different, count


def spans(lengths, steps, gap):
    # This reconstructs contiguous offsets only assuming normal FIFO and decode first.
    # No inference for shared blocks, split prompts or a sum mismatch.
    if gap:
        return None
    result = []
    pos = 0
    for step, (new, rows, active, decr) in enumerate(steps):
        if pos == len(lengths):
            if new or rows:
                return None
            continue
        chunk = lengths[pos:pos+new]
        if not (0 < new == len(chunk) and sum(chunk) == rows and
                0 <= active <= pos and active <= decr <= 2*active and rows+decr >= 96):
            return None
        lo = decr
        for width in chunk:
            result.append((step, lo, lo+width, rows+decr))
            lo += width
        pos += new
    return result if pos == len(lengths) else None


def local(layout, classes):
    _, lo, hi, total = layout
    end = (hi-lo)*5120
    result = []
    for stop, tag in profile(((total-lo,lo),),classes):
        result.append((min(end,stop),tag))
        if stop >= end:
            break
    need(result and result[-1][0] == end, "incomplete local layout")
    return tuple(result)


def inside(req, result, first, layout, classes):
    groups = defaultdict(list)
    for i, ids in enumerate(req["prompt"]):
        groups[tuple(ids)].append(i)
    for key, slots in groups.items():
        for i,j in combinations(slots,2):
            u,v = result[i],result[j]
            pos = next((k for k,(a,b) in enumerate(zip_longest(u[0],v[0]), 1) if a != b), None)
            rec = dict(pair=[first+i,first+j], length=len(key), output_lengths=[len(u[0]),len(v[0])],
                       same_response=u==v, first_difference=pos)
            if layout:
                x,y = layout[i],layout[j]
                rec.update(positions=[x,y], same_step=x[0]==y[0],
                           k64_rows=count(different(local(x,classes),local(y,classes))))
            yield rec


def full_reuse(lengths, steps, gap):
    # A full block can be elided only when at least one token remains.
    # An intermediate total generally admits several assignments.
    if not gap:
        return spans(lengths, steps, gap)
    hits = [(size-1)//896*896 for size in lengths]
    if sum(hits) != gap:
        return None
    return spans([n-h for n,h in zip(lengths,hits,strict=True)], steps, 0)


def audit(l, review, home, *, include_apc=False, observer=None):
    classes = classes_from(home)
    final = read(review, FINAL)["profiles"]
    result = {}
    for key, ref in final.items():
        need(ref["indices"] == list(STAGES), "stages")
        cases = []
        partial = []
        frontier = Counter()
        counts = defaultdict(Counter)
        losses = []
        for i, pin in zip(STAGES, ref["receipts"], strict=True):
            old = l.parent/OLD
            job = (l/"tw200-fill.Sf0MITCl" if i < 20 else
                   old/"tw180-release.PXYluumt" if i <= 95 else l/"tw195-resume.4gXHL2fW")
            part = job/key/f"part-{i:03d}"
            a, b = [read(part/(arm+".score.json")) for arm in "AB"]
            need(manifest(part, [a["owner"],b["owner"]]) == pin, "manifest")
            roots = [(old if i < 20 else job.parent)/a["owner"]/"native",
                     job.parent/b["owner"]/"candidate"]
            for root in roots:
                check_list(root.parent, part/(root.parent.name+".evidence"), full=True)
            packets = [batch_rows(root,i,s["scored"]) for root,s in zip(roots,[a,b],strict=True)]
            cursor = 1483 + interval(i)[0]
            for p,q in zip(*packets,strict=True):
                name = f"batch-{cursor:05d}"
                file = roots[0]/name/"REQUEST.json"
                need(p[:2]==q[:2] and p[0]==cursor and digest(file)==p[1],"packet")
                req = read(file)
                prompts = req["prompt"]
                lengths = list(map(len,prompts))
                assign = full_reuse if include_apc else spans
                layouts = [assign(lengths,z[2],z[3]) for z in [p,q]]
                if include_apc and p[3]!=q[3]:
                    layouts = [None,None]  # different APC histories are not interchangeable
                if include_apc and not all(layouts):
                    partial.append(cursor)
                us,vs = [answers(r/name,req) for r in roots]
                if len({tuple(x) for x in prompts}) < len(prompts):
                    pairs = [list(inside(req,w,cursor,layout,classes))
                             for w,layout in zip([us,vs],layouts,strict=True)]
                    for left,right in zip(*pairs,strict=True):
                        need(left["pair"]==right["pair"],"duplicate mismatch")
                        cases.append(dict(A=left,B=right,exact_against_A=[
                            us[j-cursor]==vs[j-cursor] for j in left["pair"]]))
                for j,(prompt,u,v,x,y) in enumerate(zip(prompts,us,vs,p[4],q[4],strict=True)):
                    need(x["ordinal"]==y["ordinal"]==cursor+j,"ordinal")
                    observation(req,prompt,u,x)
                    observation(req,prompt,v,y)
                    tag = "unknown"
                    if all(layouts):
                        r,t = (z[j] for z in layouts)
                        if r[1:] == t[1:]:
                            tag = "same_span_height"
                        elif local(r,classes) == local(t,classes):
                            tag = "same_tree_new_layout"
                        else:
                            tag = "different_tree"
                    changed = u[0]!=v[0]
                    lost = x["correct"] and not y["correct"]
                    if observer is not None and all(layouts):
                        observer(key,cursor,j,tag,p[2],q[2],layouts,u[0],v[0],lost)
                    counts[tag].update(rows=1,token_changed=int(changed),lost=int(lost),
                                       first_token_changed=int(u[0][0]!=v[0][0]))
                    if include_apc and changed and tag == "same_span_height":
                        r,t = (z[j] for z in layouts)
                        front = (r[0]==t[0] and p[2][:r[0]+1] == q[2][:t[0]+1])
                        frontier["same_leading_steps" if front else "different_leading_steps"] += 1
                        if front:
                            frontier["first_token_changed"] += int(u[0][0]!=v[0][0])
                            frontier["next_step_different"] += int(
                                p[2][r[0]+1:r[0]+2] != q[2][t[0]+1:t[0]+2])
                    if lost:
                        if include_apc and all(layouts):
                            left,right = [z[j] for z in layouts]
                            losses.append([cursor+j,tag,left,right,
                                count(different(local(left,classes),local(right,classes)))])
                        else:
                            losses.append([cursor+j,tag])
                cursor += len(prompts)
            need(cursor == 1483+interval(i)[1],"coverage")
        total = sum(counts.values(),Counter())
        need(total["rows"]==14042 and total["token_changed"]==14042-ref["exact"]
             and [r[0] for r in losses]==ref["frozen"]["lost"],"frozen totals")
        result[key] = dict(by_geometry=counts,losses=losses,packet_duplicates=cases)
        if include_apc:
            result[key].update(unknown_packets=partial, frontier=frontier)
    return dict(profiles=result, observed_rank_order=False, formal=False, lossless=False)


if __name__=="__main__":
    need(len(sys.argv) in (4,5) and sys.argv[4:] in ([],["--max-reuse"]), "arguments")
    print(json.dumps(audit(*map(Path,sys.argv[1:4]), include_apc=sys.argv[4:]==["--max-reuse"]),sort_keys=True))

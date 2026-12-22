"""Read the closed S52 B and the sealed S42 A/B. No service/device actions.

Place here in a new directory under D with S52, S42, S47, tw19wd and
tw22paper on PYTHONPATH. python3 -B focus53.py --helpers "$D/pressure02"
Exit 0 = observed recovery on this trajectory only. 2 = different or missed.
Exit 1 = incomplete, unexpected or inconsistent evidence.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace as NS

STAGE = "tw52-lse.b6NwYFJg"
PROOF = "tw47-proof.a1Rl7FRR"
RELAY = [b"2129201",b"702404486"]
PINS = {
    "launch.sha256":"976c1a24e7b67de868d25c7b6c99d921839041a18c0d5878a6926963ed3620ff",
    "free52.py":"c191ed43a74d713117ed99f584d39c4d38f5d12a5fa755abb99b018d737c61d4",
    "lse52.py":"8680e4cfb314a2bf76432b4186cf40ed38202484092b4003ea036841793595cf",
    "relay52.sh":"9091341ea45b7f6b57e7ba2ee4a9307c7e6eff961d4db8506c72d7b96fdfabf7",
    "plan.json":"6bada30aa6be90e0f3b0991f33ffe9a6a8111d221aea75aaa50b93d27815b475"}
RESULT47 = "read.d0EKN9i3/result.json"
S47 = "b8ccdf578ecbb3a07ee065e9b780eac94f969e2723f9507d21d5f8660a3e72ba"
LIMITS = dict(formal=False,formal_pairs=0,diagnostic_only=True,lossless_credit=False,
              timing_authorized=False,numerical_gate_passed=False,causal_attribution=False,
              original_timing_protocol=False,full_state_credit=False,cache_state_checked=False,
              unselected_bonus_checked=False,hidden_logits_scope="rank 0 request-20 committed only")


def need(ok,why):
    if not ok:
        raise ValueError(why)


def raw(path):
    need(path.is_file() and not path.is_symlink(),"missing or linked receipt")
    return path.read_bytes()


def sha(path):
    return sha256(raw(path)).hexdigest()


def terminal(root):
    """Do not open a pending owner's evidence, even if a partial audit exists."""
    relay = root/"relay52"
    need(not relay.is_symlink() and raw(relay/"identity").split()==RELAY,"relay identity")
    status = raw(relay/"exit").strip()
    need(status in (b"0",b"2") and status==raw(root/"audit-exit").strip(),"unfinished relay")
    owner, = root.parent.parent.glob("tw52-b1.*")
    need(owner.is_dir() and not owner.is_symlink() and re.fullmatch(r"tw52-b1\.[A-Za-z0-9_-]+",owner.name)
         and raw(owner/"exit_code").strip()==b"0"
         and json.loads(raw(root/"start"))["owner"]==owner.name,"MAIN owner")
    lines = raw(relay/"log").splitlines()
    pins = {}
    for path in (root/"start",root/"audit.json",root/"evidence",owner/"SHA256SUMS"):
        pin = sha(path)
        need((pin+"  "+path.name).encode() in lines,"missing relay commitment")
        pins[path.name] = pin
    return owner,int(status),pins


def checked_once(path,data):
    # free52.audit normally creates the inventory when first called.
    need(raw(path)==data,"inventory mismatch")


def point(position):
    first = position==495
    return dict(step=822 if first else 828,slot=11,width=13 if first else 12,
                total=25 if first else 24,role="rejected" if first else "accepted",
                absolute_input_position=32768+position-2,physical_query_row=22,
                compressed_score_row=22,same_13_request_shape=first)


def profile(left,right):
    """Only field names, counts and offsets leave memory."""
    need(len(left)==len(right)==512,"wrong focus coverage")
    result = {}
    for key in ("hidden","logits","top","choice","role","prefix","draft"):
        indices = [i for i,(l,r) in enumerate(zip(left,right),1) if l[key]!=r[key]]
        result[key] = dict(count=len(indices),first=indices[0] if indices else None,
                           at_495=495 in indices,at_506=506 in indices)
    return result


def decide(original,doc,positions,deltas,status):
    """Separate an observed hit, its causal context, and later alignment."""
    a,old,new = (positions[k] for k in ("A","old_B","new_B"))
    old_diff = deltas["old_B_vs_A"]
    need(original["diagnostic_exit"]==2 and original["first_layout"] is None
         and original["alignment"]["matched_outputs"]==17408
         and original["focus"]["scan"]["comparable_rows"]==512
         and a==old=={"495":point(495),"506":point(506)}
         and all(old_diff[k]["count"]==18 and old_diff[k]["first"]==495 for k in ("hidden","logits"))
         and old_diff["top"]["first"]==499, "S42 origin not reproduced")
    native,ext = doc["native"],doc["extension"]
    ranks = ext["ranks"]
    need([r["rank"] for r in ranks]==[0,1,2,3]
         and all(r["physical"]==r["rank"]+2 and r["score_calls"]==16*len(r["steps"])
                 and r["steps"]==sorted(set(r["steps"])) and set(r["steps"])<=set(ext["eligible"])
                 for r in ranks)
         and ext["score_calls"]==sum(r["score_calls"] for r in ranks),"rank coverage")
    common = [s for s in ext["eligible"] if all(s in r["steps"] for r in ranks)]
    need(common==ext["steps"] and ext["complete"] is bool(common and common==ext["eligible"]
         and not ext["nonfinite"]),"coverage accounting")
    for pos,p in new.items():
        cell = ext["focus"][pos]
        hit = p["step"] in common
        need((cell["step"],cell["slot"],cell["flat"])==
             (p["step"],p["slot"],p["compressed_score_row"]) and cell["covered"] is hit
             and cell["slot11_primary"] is (hit and cell["slot"]==11 and cell["flat"]==22)
             and (not hit or p["same_13_request_shape"]),"placement mismatch")
    need(status==(native["diagnostic_exit"] if ext["complete"] else 2)
         and status in (0,2) and all(doc[k] is False for k in
         ("formal","lossless_credit","numerical_gate_passed","timing_authorized","causal_attribution")),
         "incorrect S52 status")
    focus = native["focus"]
    scan = focus["scan"]
    comp = scan["comparable_rows"]
    prefix = comp>=495 and scan["matched_through_step"]>=822
    hit = (new["495"]==a["495"] and ext["focus"]["495"]["slot11_primary"]
           and not any(r["step"]==822 for r in ext["nonfinite"]))
    downstream = (new["506"]==a["506"] and not ext["focus"]["506"]["covered"])
    alignment = native["alignment"]
    events = alignment["events"]
    aligned = (native["first_layout"] is None and alignment["first_worker_rank_difference"] is None
               and comp==512 and alignment["matched_outputs"]==17408
               and all(len(events[k])==11 and all(v==n for v in events[k].values())
                       for k,n in (("warm_matches",1024),("measured_matches",16384))))
    restored = all(not v["count"] for v in deltas["new_B_vs_A"].values())
    previous = deltas["new_B_vs_old_B"]
    old_split = all(previous[k]==old_diff[k] for k in old_diff)
    ok = bool(status==0 and ext["complete"] and aligned and hit and downstream and prefix
              and comp>=506 and restored and old_split and all(native["original_gates"].values())
              and all(native["additional_gates"].values()))
    return dict(**LIMITS,complete=True,diagnostic_exit=0 if ok else 2,relay_exit=status,
                observed_recovery=ok,original_S42_failure_retained=True,
                first_layout=native["first_layout"],first_by_field=native["first_by_field"],
                first_worker_rank_difference=alignment["first_worker_rank_difference"],
                matched_outputs=alignment["matched_outputs"],measured_exact=alignment["measured_exact"],
                warm_exact=alignment["warm_exact"],events=events,arms=native["arms"],
                original_gates=native["original_gates"],additional_gates=native["additional_gates"],
                focus=dict(request="request-20",positions=positions,differences=deltas,
                           scan=scan,prefill=focus["prefill"],first_fields=focus["first_fields"],
                           direct_495_hit=hit,comparable_495=prefix,downstream_506=downstream,
                           comparable_506=comp>=506,previous_split_reproduced=old_split),
                coverage=dict(complete=ext["complete"],eligible=ext["eligible"],steps=common,
                              rank_steps=[r["steps"] for r in ranks],score_calls=ext["score_calls"],
                              nonfinite=ext["nonfinite"]))


def inspect(helpers):
    d = helpers.parent
    root = d/STAGE
    need(helpers.name=="pressure02" and helpers.absolute()==helpers.resolve(strict=True)
         and root==root.resolve(strict=True),"unbound scope")
    owner,status,pins = terminal(root)
    proof = d/PROOF
    need(all(sha(root/name)==pin for name,pin in PINS.items()) and sha(proof/RESULT47)==S47,
         "source or previous result drift")
    import free52 as z
    old,f = z.old,z.f
    need(z.ROOT==root and Path(z.__file__).resolve()==root/"free52.py"
         and Path(old.__file__).resolve()==proof/"check_free47.py", "wrong reader")
    f.check_list(root,root/"launch.sha256",full=False)
    ctx = z.setup(helpers)
    checked_once(root/"plan.json",f.encoded(z.frozen(ctx)))
    views = {}
    def capture(*args):
        views["new"] = z.read(*args)
        return views["new"]
    def prior(*args):
        views["old"] = old.reopen(*args)
        return views["old"]
    # Recompute the sealed audit once. Retain the same validated views to
    # query both points even if no first difference was emitted this time.
    adapter = NS(summarize=old.summarize,reopen=prior)
    doc = f.private(z.audit,once=checked_once,read=capture,old=adapter)(helpers,ctx,owner)
    checked_once(root/"audit.json",f.encoded(doc))
    mod,g,q,a,b,p,report,files = views["old"]
    need(mod is f and doc["owner"]==owner.name and doc["stage"]=="S52" and doc["free"] is True,
         "wrong service")
    previous = old.summarize(f,g,q,a,b,p.prompts,p.prior,report)
    previous["file_sha256"] = files
    need(f.encoded(previous)==f.encoded(json.loads(raw(proof/RESULT47))),"S47 recheck")
    x = views["new"]
    positions = {key:{str(i):old.coordinates(g,v,i) for i in (495,506)}
                 for key,v in (("A",a),("old_B",b),("new_B",x))}
    deltas = {"old_B_vs_A":profile(a.focus,b.focus), "new_B_vs_A":profile(a.focus,x.focus),
              "new_B_vs_old_B":profile(b.focus,x.focus)}
    result = decide(previous,doc,positions,deltas,status)
    need(not re.search("[0-9a-f]{64}",json.dumps(result,allow_nan=False)),"private value")
    need(terminal(root)==(owner,status,pins),"changed terminal")
    result.update(owner=owner.name,file_sha256=dict(pins,**PINS,reviewer=sha(Path(__file__)),S47=S47))
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--helpers",required=True,type=Path)
    try:
        answer = inspect(cli.parse_args().helpers)
    except Exception as exc:
        frames = []
        tb = exc.__traceback__
        while tb:
            frames.append([Path(tb.tb_frame.f_code.co_filename).name,tb.tb_lineno])
            tb = tb.tb_next
        answer = dict(**LIMITS,complete=False,diagnostic_exit=1,error=type(exc).__name__,frames=frames)
    print(json.dumps(answer,sort_keys=True,allow_nan=False))
    raise SystemExit(answer["diagnostic_exit"])

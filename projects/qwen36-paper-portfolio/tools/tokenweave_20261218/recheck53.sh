#!/usr/bin/env bash
# Run only on the evidence host, after S53 closes. No new service or device.
set -euo pipefail
unset PYTHONOPTIMIZE
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
D=$(realpath "${1:?pass original evidence directory}")
F=${2:-$(cd "$(dirname "$0")" && pwd -P)}
r=$(dirname "$D")
W="$D/tw38-oracle.PYEzbwtI"
J="$D/tw53-timing.IG1UuPCn";cd "$J"
sha256sum --quiet -c launch.sha256
owner="$r/tw53-m1.wDAnx3gO"
test "$(awk '{print $1,$22}' "$owner/owner.procstat")" = '2134380 702574058'
test "$(cat relay_measure/identity)" = '2130158 702459743'
test "$(cat "$owner/exit_code")" = 0
test "$(cat relay_measure/exit)" = 2
test "$(cat verdict-exit)" = 2
echo "2da75282ff6683b0e1eb5d1d29ad7ca14e46cd24a9b44ae13d2786a341070ea0  http.json" | sha256sum --quiet -c -
echo "ddaafb225d31611e73d19bccca6d5feb34279bd87a9b8135042f0775f6133b33  verdict.json" | sha256sum --quiet -c -
echo "1ee4e0091fc05f9688bfa943490e17073c15be960d353c85b18911431cdf6fbd  $owner/SHA256SUMS" | sha256sum --quiet -c -
(cd "$owner" && sha256sum --quiet -c SHA256SUMS)
echo "d153f50eccf0d10dfb1f9e3e35d8622b16a04060819c70897027e96d7b9b7608  tw53-m1.wDAnx3gO.evidence" | sha256sum --quiet -c -
(cd "$owner" && sha256sum --quiet -c "$J/tw53-m1.wDAnx3gO.evidence")
test -s http.json && test -s verdict.json
sha256sum gate.json http.json verdict.json "$owner/SHA256SUMS" tw53-m1.wDAnx3gO.evidence
cat "$owner/started_target_clock" "$owner/ended_target_clock"
rc=0
PYTHONPATH="$W:$D/tw22paper" python3 -B measure41.py audit "$W" "$owner" --lists "$J" --report "$J/http.json" | cmp - verdict.json || rc=$?
test "$rc" = "$(cat verdict-exit)"
echo "independent verdict reproduced $rc"
PYTHONPATH="$F" python3 -B - "$D" <<'PY'
from pathlib import Path
import math,sys,hashlib,json,goal36
d = Path(sys.argv[1])
docs=goal36.read_docs()
past=goal36.summarize(*docs,target=d)["diagnostic"]
prior=goal36.rehash(d,docs[1]["stages"]["lm"])["tw26-lm.json"]
def bind(name,pin=None):
    raw=Path(name).read_bytes()
    if pin: assert hashlib.sha256(raw).hexdigest()==pin
    return json.loads(raw)
gate=bind("gate.json","69d7b6af2ee7829a991fc1b422994f5e72bea9dbbc6636b58fa2b6f99006687f")
v=bind("verdict.json")
x=bind("http.json",v["report_sha256"])
assert gate["allow_single_diagnostic"] and not gate["formal"] and not v["formal"]
assert x["prompts_sha"]=="ac61bd44c17e9420c642ed16891edf8714b2184bc4db9a623c48cbf79b0e9ea6" and x["diagnostic_only"]
assert v["owner"]==x["owner"]=="tw53-m1.wDAnx3gO"
assert not v["observer"] and not v["profiling"] and v["measured_boundary_checks"]==0
assert x["measured_exact"]==v["measured_exact"] and x["mode"]=="measure"
keys=("wall_s","output_tok_s","ttft_ms","tpot_ms","e2e_ms")
def arm(y):
    a={k:y[k] for k in keys}
    assert all(math.isfinite(z) and z>0 for z in a.values())
    assert math.isclose(a["wall_s"]*a["output_tok_s"],32*512,abs_tol=1e-6)
    return a
a=arm(x["A"])
b=arm(x["B"])
parent=arm(prior["B"])
assert a==arm(prior["A"])
def net(base):
    return {k:(1 if k=="output_tok_s" else -1)*100*(b[k]/base[k]-1) for k in keys}
changes=net(a)
for k in keys[1:]:
    assert math.isclose(changes[k],x["changes"][k]["improvement_pct"],abs_tol=1e-8)
assert x["A"]["measured_apc"]==x["B"]["measured_apc"]==0
assert x["A"]["warm_apc"]==x["B"]["warm_apc"]
proof={k:v[k] for k in ("owner","manifest_sha256","stage_evidence_sha256","report_sha256","entry_sha256","audit_exit","observer","profiling","measured_exact","prior_shape_coverage_complete","projection_observed_steps_per_rank","projection_observed_layers_per_rank","projection_eligible_steps_from_engine","vtc_direct_calls","guard_bypass_steps","uncovered_projection_rows","uncovered_vtc_shape_layers","exact_roundtrips","free_http_exit","free_http_exact","exact_streams","vtc_verified_calls","formal_pairs")}
def part(y):
    keys=("mixed_steps","eligible_steps","mixed_total","mixed_s","step_s","peak_http_inflight","release_spread_ms","geometry_sha256","bypassed_steps")
    result={k:y.get(k) for k in keys}
    result["other_s"]=y["wall_s"]-y["mixed_s"]
    result["mean_mixed_ms"]=y["mixed_s"]/y["mixed_steps"]*1000
    result["context_rows"]=y["geometry"]["context_rows"]
    result["pressure"]={k:y["pressure"].get(k) for k in ("running_peak_sampled","waiting_peak_sampled","preemptions","kv_peak_sampled","sample_failures")}
    assert y["peak_http_inflight"]==32 and y["geometry"]["context_rows"]==32*65536
    return result
parts={"native":part(x["A"]),"parent":part(prior["B"]),"current":part(x["B"])}
out=dict(time_parts=parts,current_A=a,previous_B=parent,current_B=b,vs_native_pct=changes,vs_parent_pct=net(parent),
         seconds_saved=a["wall_s"]-b["wall_s"],seconds_to_15=b["wall_s"]-a["wall_s"]/1.15,
         seconds_to_30=b["wall_s"]-a["wall_s"]/1.30,historical=past,
         at_15_speed_only=b["output_tok_s"]>=a["output_tok_s"]*1.15,measured_apc=0,
         formal=False,accuracy=False,lossless=False,proof=proof)
print(json.dumps(out,sort_keys=True,allow_nan=False))
PY
date -u
PYTHONPATH="$F" python3 -B - "$D" <<'PY'
import json,pathlib,sys,hashlib,goal36
from itertools import combinations
from statistics import median
d=pathlib.Path(sys.argv[1])
r=d.parent
u=d/"tw53-timing.IG1UuPCn"
doc=goal36.read_docs()[1]
old=goal36.rehash(d,doc["stages"]["lm"])["tw26-lm.json"]
def verified(p,pin):
    x=p.read_bytes()
    if hashlib.sha256(x).hexdigest()!=pin:raise ValueError("unsealed")
    return json.loads(x)
new=verified(u/"http.json","2da75282ff6683b0e1eb5d1d29ad7ca14e46cd24a9b44ae13d2786a341070ea0")
roles={"A":("q64cap-A-natural02.yGux2Bo8","native"),"C":(old["owner"],"candidate"),"S38_verify":("tw38-lv.auRzbUnF","candidate"),"S38_measure":(new["owner"],"candidate")}
keys=["warmup-%02d"%i for i in range(2)]+["request-%02d"%i for i in range(32)]
roles.update({"native38":("tw38-statea.UOtTjDRv","Aobs"),"free41":("tw41-c3b.DLbb60jg","Bobs"),"native50":("tw50-r2.0W2qwUEZ","Aobs"),"native27":("tw27-a64.dBUWCdn5","Aobs")})
rr={}
for arm,(name,f) in roles.items():
    root=r/name
    assert root.parent==r and not root.is_symlink() and (root/"exit_code").read_text().strip()=="0"
    rr[arm]={}
    for key in keys:
        b=root/f/"client"/key
        x=json.loads((b/"receipt.json").read_bytes())
        assert x["key"]==key and not x["error"] and x["http_status"]==200 and x["finish_reasons"]==["length"]
        assert hashlib.sha256((b/"response.sse").read_bytes()).hexdigest()==x["sse_sha256"]
        assert len(x["output_token_ids"])==512 and all(type(t)==int and t>=0 for t in x["output_token_ids"])
        assert x["usage"][0]["prompt_tokens"]==65536 and x["usage"][0]["completion_tokens"]==512
        rr[arm][key]=x
vs={}
for left,right in combinations(roles,2):
    hits={}
    for key in keys:
        a,b=rr[left][key],rr[right][key]
        assert a['request_sha256']==b['request_sha256'],(left,right,key)
        pos=next((i for i,(x,y) in enumerate(zip(a["output_token_ids"],b["output_token_ids"]),1) if x!=y),None)
        if pos:hits[key]=pos
    if left=="A" and right in ("C","S38_measure"):
        assert hits=={q["key"]:q["first_difference"] for q in (old if right=="C" else new)["first_differences"]}
    fail=[v for k,v in hits.items() if k in keys[2:]]
    vs[left+"-"+right]=dict(at_one=sorted(k for k in hits if hits[k]==1), warm_exact=2-len(hits)+len(fail),exact=32-len(fail),
        first_position=sum(p==1 for p in fail),min=min(fail,default=None),median=median(fail) if fail else None,max=max(fail,default=None))
subset={k:m for k,m in vs.items() if k.startswith("S38_measure") or k=="free41-native50"}
def same(target,key,length):
    ids=rr[target][key]["output_token_ids"][:length]
    return [k for k in ("A","native27","native38","native50") if rr[k][key]["output_token_ids"][:length]==ids]
natives={t:{key:[same(t,key,1),same(t,key,512)] for key in ("request-01","request-23")} for t in ("S38_measure","S38_verify")}
print(json.dumps(dict(arms=roles,comparison={k:v for k,v in vs.items() if not any(t in k for t in ('free41','native27','native38','native50'))},subset=subset,observed=natives,measure_seen=sum(bool(same("S38_measure",key,512)) for key in keys[2:])),sort_keys=True))
PY
date -u

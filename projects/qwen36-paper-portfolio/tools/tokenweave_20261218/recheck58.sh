#!/usr/bin/env bash
# S58, read only. Preserve free-order mismatches without printing token IDs.
set -euo pipefail
D=$(realpath "${1:?paper experiment directory}")
F=$(realpath "${2:?repository tokenweave tools directory}")
r=$(dirname "$D")
owner="$r/tw58-v1.F6NcRVMw"
L="$D/tw58-build.DAdgzDy0"
T="$D/tw58c32.DAdgzDy0"
tag=tw58-v1
[[ "$#" == 2 && $(id -u) == 2101 && ! -L "$owner" ]]
unset PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
echo "ffce11f2f8b2ff643a7244ba306e3b5977c2557771a355cae7f5e8ce980e2b06  $F/free26_sse.py"|sha256sum --quiet -c -
cd "$L"
echo "9004a5c350f3772fd564340865edc33314e54a6a46b43e48e28f9d9001dc5304  launch.sha256"|sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
python3 -B "$L/port58.py" check "$D/tw26c32" "$T"|cmp - plan.json
grep -qx 0 "$owner/exit_code"
# This archived run wrote reports and then failed in the shell's EXIT
# trap after changing directory. No terminal file was created. Bind the
# exact original log and operator observation. Never synthesize an exit.
[[ ! -e relay58/exit && ! -L relay58/exit ]]
sha256sum --quiet -c - <<'RELAY'
c4bffed1e69675fee3ed516315f5b19dd27a8a7a4e4b349f803944c88896dc89  relay58/log
ed75c29ab6a265964dfa09e57986fca4a1d10e5b124549c84f0305676a447848  relay58/identity
RELAY
grep -Fxq 'HTTP=2 coverage=0' relay58/log
cd "$T"
# The two S26 listings were also recorded in exp-20261221-tokenweave-logical.
# The historical native listing hashes were read before this service ended.
inventory() {
    find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
}
while read -r path seal evidence;do
    (cd "$r/$path";grep -qx 0 exit_code
     echo "$seal  SHA256SUMS" | sha256sum --quiet -c -
     sha256sum --quiet -c SHA256SUMS
     [[ $(inventory | sha256sum | cut -d' ' -f1) == "$evidence" ]])
done <<'HISTORY'
ppas-q32-A-probe02.zpMY6PPS 7054dc555cadf230cd3d2bf863691d8e1523fb11d7ab370f30b9a147370c61ae ea2153ed530345393129b8b2fdc2eb3b61a4e25bc3a1981a7cebd8874eb5d8c6
tw19-a32-r2.1ZS7mGtE 475a04b3b59ab3e90695e5866a606ccd82db3742ef6ea04c8778db04930c1cb3 439f136cf626150fb5f6d6a50b4babba606aa6e1670319b74ae0508b3193c772
tw19-obs32a.FJ0XuUzu 36aa1b6243cfd745ebdc181aa8fd2c185c4c17ac30988a25de2abbca3cc05dcb 8d1a2a529cba174c21f36b11ac480c1ce64c19c873f4fd19ed149c30dbd4b8ce
tw26-cv.9PbeK9jV 3bb28940267dc82420b0566bb3e049c37cfd97cbc473e0aea52c0b9426d4ba3c bba969b5aa5324ac2157cbf8bdf9123f00e3bc1c4e4e0c5031cfb1683ce909a2
tw26-cm.0sA8Nq8d a16fc7ae069b42dda68b5fd2e08676200a4387630b77d75dd6defa4e406bf4d0 1fd6856017c43ef17b72c0c820a2512aa3567892b5dc401153df33be2e2796e2
HISTORY
list="$T/$(basename "$owner").evidence"
[[ -f "$list" && ! -L "$list" ]]
grep -Fxq "$(sha256sum "$list")" "$L/relay58/log"
(cd "$owner";sha256sum --quiet -c SHA256SUMS;sha256sum --quiet -c "$list";inventory|cmp - "$list")
sha256sum --quiet -c - <<'REPORTS'
ecb94814327642efffeb0a44591dd48536e5fbf138784f2d4da6f8b7d5940d60  tw58-v1-audit.json
03535a7865a284ad27120f16388c2e73d32e0242eda173881fbfad202754cca3  tw58-v1-coverage.json
afae6a9b49ab02175e1b83fd12ad85c7f7f63927c1cbcc1d7469a4ae0bb15c3b  tw58-v1-extra.json
466f6105f1baf5665e40b04fc88b32f1ec4e81d34a33355386efb645c0d5c839  tw58-v1-plan.json
17da8f1d31009ee4121cf68ac8112595fbf5339d826472c15eb2211becdef2cf  tw58-v1.json
4ad04dc83c134b3cc9b48775116e04a23cb3cb333274055c1dd5a99c0e715ef9  tw58-v1.F6NcRVMw.evidence
REPORTS
python3 -B mp_run.py plan "$D/pressure02" verify.json|cmp - "$tag-plan.json"
http=0
python3 -B audit_mix.py "$D/pressure02" verify.json "$owner" | cmp - "$tag.json" || http=$?
[[ "$http" == 2 ]]
# audit_live also imports and re-runs the original HTTP auditor.
python3 -B audit_live.py "$owner" "$tag.json"|cmp - "$tag-audit.json"
python3 -B vtc22_audit.py "$owner" "$tag-audit.json"|cmp - "$tag-extra.json"
python3 -B "$L/port58.py" coverage "$D/tw26c32" "$T" \
    --reports "$owner" "$tag-audit.json" "$tag-extra.json"|cmp - "$tag-coverage.json"
python3 -B - "$F" "$r" "$owner" "$tag" "$L" <<'PY'
from pathlib import Path
import sys,json
tools,scope,owner,tag,build=sys.argv[1:]
sys.path.insert(0,tools)
import free26_sse as proof
r=Path(scope)
roots=[r/"ppas-q32-A-probe02.zpMY6PPS/native", Path(owner)/"candidate",
       r/"tw26-cv.9PbeK9jV/candidate",r/"tw26-cm.0sA8Nq8d/candidate"]
check=proof.check
x=proof.analyze(roots,32768)
# A single hit in a native run demonstrates an alternative was observed,
# not the cause of the candidate's difference. Retain the native traces separately.
roles=dict(zip("avmp",[p.parent.name for p in roots]))
native={"a2":r/"tw19-a32-r2.1ZS7mGtE/native","obs":r/"tw19-obs32a.FJ0XuUzu/Aobs"}
roles.update({k:v.parent.name for k,v in native.items()})
agreements={}
for name,control in native.items():
    y=proof.analyze([roots[0],roots[1],control,roots[2]],32768)
    agreements[name]=dict(vs_a=y["exact"]["am"],vs_v=y["exact"]["vm"],
                          same_alternative=y["shared_first"])
seen=set().union(*(row["same_alternative"] for row in agreements.values()))
repeated=sorted(set(x["shared_with_parent"])-seen)
def load(s):
    return json.loads(Path(tag+s).read_bytes())
wire,project,gdn,c=(load(s) for s in (".json","-audit.json","-extra.json","-coverage.json"))
check(x["exact"]["av"]==wire["measured_exact"]==project["measured_http_exact"],"SSE mismatch")
rc=0 if wire["exact_streams"]==34 else 2
check(rc==load("-http-exit")==2
      and load("-coverage-exit")==0, "controller receipt")
check(project["mode"]==gdn["mode"]=="verify" and c["exact_roundtrips"]==692 and
      c["actual_input_checks"]==project["boundary_checks"]>0 and
      gdn["direct_calls"]==gdn["verified_calls"]==c["verified_calls"]>0, "incomplete checks")
print(json.dumps(dict(owner=Path(owner).name,formal=False,numerical_gate_passed=False,
    mode="verify",service=0,free_http=rc,replay_ok=True,requests=32,
    controller_exit=1,exit_file_missing=True,
    mixed=project["total_mixed"],selected=project["eligible_steps"],
    boundary=project["boundary_checks"],inputs=c["actual_input_checks"],
    vtc_verified=gdn["verified_calls"],vtc_completed=gdn["completed_steps"],
    exact_roundtrips=c["exact_roundtrips"],warm_exact=wire["exact_streams"]-wire["measured_exact"],
    roles=roles,native_observations=agreements,repeated_without_native_match=repeated,
    exact=x["exact"],shared_first=x["shared_first"],shared_with_parent=x["shared_with_parent"],
    gaps={k:v["av"] for k,v in x["details"].items() if v["av"] is not None}),
    sort_keys=True))
PY

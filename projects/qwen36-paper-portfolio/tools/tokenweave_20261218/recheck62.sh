#!/usr/bin/env bash
# Original yyp host only. Does not launch a server or request a device.
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
D=$(realpath -e "${1:?evidence root}")
r=$(dirname "$D")
export Q38_S62_ASCEND="/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/rootfs/vllm-workspace/vllm-ascend/vllm_ascend"
H="$D/tw61-issue.Qm1FXqza"
S="$D/tw60-state.9idZHFgG"
J="$D/tw62-state.COqIN3Lw"
export PYTHONPATH="$S:$D/tw42-free.HZhvNSCt:$D/tw47-proof.a1Rl7FRR:$D/tw19wd:$D/tw22paper"
echo "2d9d5d05f67e8e38e35cfae3879f61030de244ee346e4d52365ed0b93e26a425  $S/launch.sha256" |sha256sum --quiet -c -
echo "12eb6eb2435fd981e980b397f6b102b8c56e39b8d9d6c17b357c4c585652703a  $H/launch.sha256" |sha256sum --quiet -c -
echo "442d86f9f54d6ba2775bdc1e515af4469343bd0fd2d3c04a21e2f0ca6642832d  $J/launch.sha256" |sha256sum --quiet -c -
for dir in "$H" "$S" "$J";do (cd "$dir";sha256sum --quiet -c launch.sha256);done
# Exit 2 is a valid negative result only when the independently reopened
# report is byte-identical and the original audit exit matches.
compare(){
    local expected=$1 report=$2
    shift 2
    local -a codes
    [[ "$expected" == 0 || "$expected" == 2 ]]
    set +e
    "$@" | cmp - "$report"
    codes=("${PIPESTATUS[@]}")
    set -e
    [[ "${codes[*]}" == "$expected 0" ]]
}
cd "$S"
grep -qx 2 relay60/exit
grep -qx 2 Aobs.exit
echo "e299100eb9737cfea683622d6ec3384fbffb1cd5631581318172413ea445412f  Aobs.json"|sha256sum --quiet -c -
test -s Aobs.evidence
compare 2 Aobs.json python3 -B state60.py audit "$D/pressure02" Aobs "$r/tw60-c1a.XBCWi3SF"
cd "$H"
grep -qx 2 relay61/exit
grep -qx 2 tw61-s1-exit
echo "f67c43352161fd422992fa6b91e78729b7d56af48cac91aa677af2536d15016b  tw61-s1-audit.json"|sha256sum --quiet -c -
cmp plan.json tw61-s1-plan.json
pin=443e74ad8eea44aef05270b531b7569365533de134b9eae19cd58391b655b130
compare 2 tw61-s1-audit.json bash issue61_owner.sh audit "$D" "$pin" "$r/tw61-s1.rbb35DLy/results"
cd "$J"
compare 0 plan.json python3 -B state62.py plan "$D/pressure02"
echo "Reopened S60 negative, S61 negative and S62 native block transitions."
if [[ ! -s relay62/exit ]];then
    echo "S62 B has no terminal receipt. No long-run decision."
    exit 0
fi
owners=("$r/tw62-c1b".*)
[[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
test -s evidence
cmp audit-exit relay62/exit
grep -qx 0 "${owners[0]}/exit_code"
compare "$(cat audit-exit)" audit.json python3 -B state62.py audit "$D/pressure02" "${owners[0]}"
sha256sum audit.json evidence start
echo "S62 B diagnostic exit $(cat audit-exit). No timing or full-state credit."

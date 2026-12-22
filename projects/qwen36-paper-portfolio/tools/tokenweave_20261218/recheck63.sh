#!/usr/bin/env bash
# Original yyp host only. Reopen receipts without scheduling an owner.
set -euo pipefail
D=$(realpath -e "${1:?original evidence folder}")
r=$(dirname "$D")
F=$(realpath -e "$(dirname "$0")")
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
va="/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/rootfs/vllm-workspace/vllm-ascend/vllm_ascend"
(cd "$va"
sha256sum -c - <<'RUNTIME'
a54ad360d5e377e19b50e6bf8bd467fca4ea6e8b330f5f88b1ae99c963b29ec6  patch/worker/patch_mamba_utils.py
7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e  worker/model_runner_v1.py
e9c7343b8b4dca0efd0c9372fbb10bc65132269c0d078a9ab780296770a5ae9b  ops/triton/mamba/postprocess.py
RUNTIME
for file in patch/worker/patch_mamba_utils.py worker/model_runner_v1.py ops/triton/mamba/postprocess.py;do test ! -L "$file"; done
)
export Q38_S62_ASCEND="$va"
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
T="$D/tw63-trace.Hwr3YIqK"
J="$D/tw63-span.wg5vYbOS"
U="$D/tw65-budget.G2ooYd9s"
K="$D/tw64-row.m7Tzym6M"
sha256sum --quiet -c - <<CHECK
e06e7469b53aca6d9de6aa42e53fed680272377f88689cd2b7566fa7f030b113  $T/trace63.py
c9fe78a2bb6066249cbd691c15d293967005fd03f64f6adab52ccb93b23736f0  $T/report.json
63e258ec1bbf0105dc09897a4fb0de947cb4df9b521a9d4ec2f22c92be9c4b34  $J/launch.sha256
3bda76c900d1f2540e9250a240014c5b5c8fcf017e293b9297a810a68ceb2c4d  $J/tw63-s1-audit.json
24e465c55c17bf2c1c949df8389ce5a98812b113486942850e91764c1880c6f5  $U/wall65.py
7e3b24bfbaf5b237caac872d855b4c09ec23c4dec3c48d2ca8daf6d8b7cd09a2  $U/report.json
7dd71cf2b7b6026e2ca71294dbca028a21a16cc919a7bc431f5e789eae6baab9  $K/launch.sha256
CHECK
compare 2 "$T/report.json" env -u PYTHONPATH python3 -B "$T/trace63.py" "$D"
cd "$J"
sha256sum --quiet -c launch.sha256
cmp plan.json tw63-s1-plan.json
grep -qx 2 relay63/exit
grep -qx 2 tw63-s1-exit
test ! -e tw63-h1-audit.json
o="$r/tw63-s1.qerGPG7j"
(cd "$o"
    grep -qx 0 exit_code
    echo '2ada0d61f45248e1e34801ac50ca7a687d127163df0b049d154930ef05f35dfc  SHA256SUMS'|sha256sum --quiet -c -
    sha256sum --quiet -c SHA256SUMS
)
pin=2dcdde72d61cdb66293cfac3979f939752a3f7d30ed0507612c72f12188a433f
compare 2 tw63-s1-audit.json bash span63_owner.sh audit "$D" "$pin" "$o/results"
compare 0 "$U/report.json" env PYTHONPATH="$F" python3 -B "$U/wall65.py" "$D"
L="$D/tw66-lead.emgaNn6f"
sha256sum --quiet -c - <<CHECK
ee6892b6be19dcab15853be353dde6be193ffbeeedfb363e14e04205b88393e8  $L/lead66.py
24e465c55c17bf2c1c949df8389ce5a98812b113486942850e91764c1880c6f5  $L/wall65.py
9d42fc39f3920d150ebfbbd63e02a8f691f5dc2b0fb8a49e2af49c2e30b37390  $L/report.json
CHECK
(cd "$D/tw19wd"
    compare 0 "$L/report.json" env PYTHONPATH="$D/tw19wd:$F:$L" python3 -B "$L/lead66.py" "$D"
)
echo "Reopened S62/S63 negatives, S65 wall budget and S66 handoffs."
cd "$K"
sha256sum --quiet -c launch.sha256
sha256sum --quiet -c - <<CHECK
d9e1a0e671c76471c3dd2f4f379d9f8d039b34b01f7329b95eb3c2e74669f452  $r/tw64-r1a.2fDZ5e7U/SHA256SUMS
b81022a849bc56f108eb5259ff143516b0d227f9fccfc489cf0dd44f293c64a3  Aobs.json
608ca3c8b8dd54ecd488078fb25c19cd17dfd3d710b6a4e248e76e0c577d32dd  Aobs.start
33f082d816904046699d0e99a4ecbbcfd2d77c899e201495037dd473488fb804  Aobs.evidence
CHECK
grep -qx 0 Aobs.exit
export PYTHONPATH="$D/tw42-free.HZhvNSCt:$D/tw47-proof.a1Rl7FRR:$D/tw19wd:$D/tw22paper"
test -s cache41_probe.py
compare 0 plan.json python3 -B state64.py plan "$D/pressure02"
for role in Aobs Bobs;do
    if [[ $role == Bobs && ! -s relay64/exit ]];then
        echo "Reopened S64 A only. No conclusion about B or model timing."
        exit 0
    fi
    if [[ $role == Aobs ]];then stem=tw64-r1a;else stem=tw64-r1b;fi
    owners=("$r/$stem".*)
    [[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
    grep -qx 0 "${owners[0]}/exit_code"
    test -s "$role.evidence"
    rc=$(cat "$role.exit")
    compare "$rc" "$role.json" python3 -B state64.py audit "$D/pressure02" "$role" "${owners[0]}"
    sha256sum "$role.json" "$role.start" "$role.evidence"
    if [[ $role == Bobs || $rc != 0 ]];then
        cmp "$role.exit" relay64/exit
        echo "Reopened S64 through $role, diagnostic exit $rc. No performance credit."
        break
    fi
done

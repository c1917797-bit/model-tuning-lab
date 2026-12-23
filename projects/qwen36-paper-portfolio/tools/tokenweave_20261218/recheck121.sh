#!/usr/bin/env bash
# Replay the diagnostic audits only. No MAIN registration or model service.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
F=$(realpath -e "$(dirname "$0")")
D=$(realpath -e "$1")
r=$(dirname "$D")
pin() { echo "$2  $1" | sha256sum --quiet -c -; }
owner() {
    pin "$1/SHA256SUMS" "$2"
    (cd "$1"; sha256sum --quiet -c SHA256SUMS; grep -qx "${3:-0}" exit_code)
}
stage() {
    local j="$D/$1" n="$2" launch="$3" audit="$4"
    shift 4
    pin "$j/launch.sha256" "$launch"
    pin "$j/audit.json" "$audit"
    (cd "$j"; sha256sum --quiet -c launch.sha256; grep -qx 2 audit-exit; grep -qx 2 "relay$n/exit")
    for f in "$@" "relay$n.sh"; do cmp "$j/$f" "$F/$f"; done
}
report() {
    local path="$D/$1/report.json"
    pin "$path" "$2"
    shift 2
    "$@" | cmp - "$path"
}
verify() {
    pin "$D/$1/launch.sha256" "$2"
    (cd "$D/$1"; sha256sum --quiet -c launch.sha256)
}
rejected() {
    local output=$1
    shift
    set +e
    "$@" | cmp - "$output"
    local code=("${PIPESTATUS[@]}")
    set -e
    [[ "${code[*]}" == "2 0" ]]
}
pin "$D/tw121-edge.sqhhexhM/edge121.py" 8d74844494a72caf54037b64d11595dafac4d1af65ba42880fa00c8154458c74
cmp "$F/edge121.py" "$D/tw121-edge.sqhhexhM/edge121.py"
(
    cd "$D/tw19wd";export PYTHONPATH="$D/tw73-screen.opOprF8V:$D/tw71-cycles.6JbWRMQw:$D/tw38-oracle.PYEzbwtI:$D/tw19wd:$D/tw22paper:$F:$D/tw66-lead.emgaNn6f"
    report tw121-edge.sqhhexhM be891419ab108bed0ea54a1ba404e4c6fc60454ce726cccbf37805f352f5e969 \
        python3 -B "$D/tw121-edge.sqhhexhM/edge121.py" "$D"
)
echo "S121 cycle estimates reproduced"
verify tw122-heads.pBDYy96Q ca7ae2d98ce88102cc4de45384879582c28761c60afcc92fd6a294e194c8d5a6
verify tw122-read.Jd018m0X 471256efc6f90d5926bdd6438a56a5caaec340f1a61d05bd2c4602ee82e6bf4b
for f in fla122.py worker122.sh relay122.sh; do cmp "$F/$f" "$D/tw122-heads.pBDYy96Q/$f"; done
cmp "$F/recover122.py" "$D/tw122-read.Jd018m0X/recover122.py"
report tw122-read.Jd018m0X 89e629f22f86591eaadd68c70b26b2fef47fd6f3549a916bef722a4f5d80a603 \
    python3 -B "$D/tw122-read.Jd018m0X/recover122.py" "$D"
echo "S122 original failed reader and four recovered MAIN owners reproduced"
stage tw123-hhk.uJtPU0YL 123 \
    5aa787855f68de25ee45e546e072858dfd6ff0cf4c340936f636d8bdf1bfd559 \
    398f47ebddd110cd61db0a42f04c50d0c5917c62fddf2591e43def0ef339de41 \
    state62.py depth62.py state97.py observe97.py tap69.py attach123.py state123.py hhk123.py
owner "$r/tw123-live.IKAbmJoa" ede9cab064b07a0a20fc2e2a6b5e2ff543ecbb79bdbcc9b485ada528cb1e3c0b
J="$D/tw123-hhk.uJtPU0YL"
pin "$J/start" 9a457e7520b2e4e9432b8db988ee80cf238e800d12aeb268ee07f852d73c8620
pin "$J/evidence" 23dfc4204f29403c295280777716292eb15d66e877dcb5d7b267f641190fa96c
grep -qx '2373721 706047902' "$J/relay123/identity"
(
    cd "$J"
    S="$D/tw60-state.9idZHFgG"
    N="$D/tw42-free.HZhvNSCt"
    P="$D/tw47-proof.a1Rl7FRR"
    export Q38_S62_ASCEND="/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/rootfs/vllm-workspace/vllm-ascend/vllm_ascend"
    export D ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
    entry=(env PYTHONPATH="$S:$N:$P:$D/tw19wd:$D/tw22paper" python3 -B "$J/state123.py")
    args=( "$D/pressure02")
    rejected "$J/audit.json" "${entry[@]}" audit "${args[@]}" "$r/tw123-live.IKAbmJoa"
)
echo "S123 Q32 B-only diagnostic rejection reproduced"
verify tw123-read.RUkvGFiG dc05652d7ee5c5929bb6e10731086e8882b86c907b98f87beabb992815fe6676
for f in hhk123.py read102.py read123.py; do cmp "$F/$f" "$D/tw123-read.RUkvGFiG/$f"; done
report tw123-read.RUkvGFiG d5c67450f9ecd31f4dc4b0462eacfdab56048e0516078efdd1e572397460939f \
    python3 -B "$D/tw123-read.RUkvGFiG/read123.py" "$D" 398f47ebddd110cd61db0a42f04c50d0c5917c62fddf2591e43def0ef339de41
echo "S123 three state comparisons reproduced"

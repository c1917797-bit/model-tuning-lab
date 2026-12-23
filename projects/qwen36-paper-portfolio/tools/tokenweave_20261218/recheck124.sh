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
verify tw124-v2lse.ZshaR4QC fb637e95a97a1de50a3b37781f2ae6a9583ca1d4dbf7da46477258d6928671ae
j="$D/tw124-v2lse.ZshaR4QC"
for f in fia124.py relay124.sh worker124.sh; do cmp "$F/$f" "$j/$f"; done
grep -qx '2377155 706160116' "$j/relay124/identity"
grep -qx 0 "$j/relay124/exit"
o="$r/tw124-h1-r0.physical-2.Se1yKwJf"
owner "$o" bb2004dc015430fdef09a8c7a12d019c6355ee85cfcc862783dea475bea7c50a
pin "$o/fia124.json" 890a5248402950dc1f086d0cd16355aaeac3d7039d0e8f4332d08b393814fdae
pin "$j/relay124/audit-0.json" 65d648adfd88a4b37a54ed77959525731009ac086f38130fef9222c61f0902f7
python3 -B "$j/fia124.py" --audit "$o/fia124.json" | cmp - "$j/relay124/audit-0.json"
o="$r/tw124-h1-r1.physical-3.YWkTARtH"
owner "$o" 3f4330333b087f30afc681b0a001ef89d361c2e9e253256b6ed2aac22bb493d3
pin "$o/fia124.json" a1a0bcca0c223b47fe907ddd22ae82003c7250fe15436379599eaa5725682e27
pin "$j/relay124/audit-1.json" 6d1f56d37aa33acd3852e7186d5334cfbf159fc9715e0dd9cd659a168be6c211
python3 -B "$j/fia124.py" --audit "$o/fia124.json" | cmp - "$j/relay124/audit-1.json"
o="$r/tw124-h1-r2.physical-4.zjpLiPYs"
owner "$o" c0486ef5ff48a12292d34fe90e2db960efe8de09f4d3211d014821ea21d90b41
pin "$o/fia124.json" a39aed2080a8492eece174edc206b60f018ec4a379af1160b6275f44cf594fcb
pin "$j/relay124/audit-2.json" 6fbfbd49319ba8a9d302a2941de6ca0943a78712587ec644a8024d4901c85380
python3 -B "$j/fia124.py" --audit "$o/fia124.json" | cmp - "$j/relay124/audit-2.json"
o="$r/tw124-h1-r3.physical-5.FKJtja1t"
owner "$o" 65d85e18f672265291312fa47c921864cb2156c332bfbbd8f572d0c50d495282
pin "$o/fia124.json" 160d852d27fbd2e75041b033e959d5b0044800879f3e753ed8b4554254982e39
pin "$j/relay124/audit-3.json" 674a4ef424aa19c33c69f05dacd5bfa0afc45eb274feb7c94025ef2da2d9b7c3
python3 -B "$j/fia124.py" --audit "$o/fia124.json" | cmp - "$j/relay124/audit-3.json"
echo "S124 native and v2 LSE over four independent cards reproduced"
verify tw125-rows.oWD95dqK 4846c78f1378b9a7de5d8b6fa553c12fa7b63d06c8e5df9d0d676f4869dd0037
cmp "$F/read125.py" "$D/tw125-rows.oWD95dqK/read125.py"
report tw125-rows.oWD95dqK 9cd373e4e8b1e65464f99f45b06d62a98e0bac2212bced8c832f3ca06619d9da \
    python3 -B "$D/tw125-rows.oWD95dqK/read125.py" "$D"
echo "S125 rank-zero attribution limits reproduced"
stage tw126-cycle.xRa1gixe 126 \
    f32401e4739ffca1bc004d8ceffb1dc8ffc43c92e2d6475543a37b400652d1e5 \
    30a8521cf98168ddc94c0ad2aa1c2ca1b52be13578152b6afa07c84b622e41e4 \
    state62.py depth62.py state97.py observe97.py tap69.py attach126.py shadow126.py chain109.py fia110.py read109.py cycle32.py overlap29.py state126.py hhk123.py
owner "$r/tw126-cycle.IgrlOrWq" 0d445d252928ec0f31492bb34466c3ef346ef49473a81f7a6ef42f172e4e55e2
J="$D/tw126-cycle.xRa1gixe"
pin "$J/start" a44ff6300339344955d2500fe40cc58bac79e41d428762ae33f67cb9b0511372
pin "$J/evidence" 054aa89e6b5ef48eea5d5de0ffa188f0cd5de515393cd3aa7774de64eab2846e
grep -qx '2377960 706188871' "$J/relay126/identity"
(
    cd "$J"
    S="$D/tw60-state.9idZHFgG"
    N="$D/tw42-free.HZhvNSCt"
    P="$D/tw47-proof.a1Rl7FRR"
    export Q38_S62_ASCEND="/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/rootfs/vllm-workspace/vllm-ascend/vllm_ascend"
    export D ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
    entry=(env PYTHONPATH="$S:$N:$P:$D/tw19wd:$D/tw22paper" python3 -B "$J/state126.py")
    args=( "$D/pressure02")
    rejected "$J/audit.json" "${entry[@]}" audit "${args[@]}" "$r/tw126-cycle.IgrlOrWq"
)
echo "S126 Q32 B-only diagnostic rejection reproduced"
verify tw126-read.MIZXuQtp 9a31d3b3a598484a9b55baabda00e7e116c824d071850919997618df94bf3c55
X="$D/tw126-read.MIZXuQtp"
for f in budget126.py critical33.py cross126.py read102.py read123.py read126.py; do cmp "$F/$f" "$X/$f"; done
H=30a8521cf98168ddc94c0ad2aa1c2ca1b52be13578152b6afa07c84b622e41e4
(
    cd "$D/tw19wd"
    export PYTHONPATH="$D/tw19wd:$D/tw22paper:$F"
    pin "$X/read126.json" ba8275e607a1717b632ea1de60d3fa29d705f7b02ce8b393c54c9b692e18968a
    python3 -B "$X/read126.py" "$J" "$H" | cmp - "$X/read126.json"
    pin "$X/budget126.json" dc7345769f0879e74e477a2933ff94471a3b6f3da5b6e7ae489b2c227520038c
    python3 -B "$X/budget126.py" "$J" "$H" | cmp - "$X/budget126.json"
    echo "S126 four-layer clocks and conditional budget reproduced"
    export PYTHONPATH="$J:$D/tw60-state.9idZHFgG:$D/tw42-free.HZhvNSCt:$D/tw47-proof.a1Rl7FRR:$D/tw19wd:$D/tw22paper:$F"
    pin "$X/cross126.json" 7a9d9767950a71353bf29f24f15078fa1af5899fdf9b085e5187b2325e655c80
    python3 -B "$X/cross126.py" "$J" "$H" | cmp - "$X/cross126.json"
)
echo "S126 three state comparisons and shadow replays reproduced"
verify tw126-bounds.5U8zSbar 4a034c928d9317b74f121caeaac43aa2b5b92401ebbe6bdeafe939220571dc9f
for f in boundary126.py read125.py; do cmp "$F/$f" "$D/tw126-bounds.5U8zSbar/$f"; done
report tw126-bounds.5U8zSbar 95a4322d2328dd11c7a49a881e9134705cef3c3aa0b30101be39a451eab81be9 \
    python3 -B "$D/tw126-bounds.5U8zSbar/boundary126.py" "$D"
echo "S126 rank-zero step 822 boundaries reproduced"

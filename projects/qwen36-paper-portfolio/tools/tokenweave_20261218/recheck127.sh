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
stage tw127-active.9L294e92 127 \
    3f32c24b56ec33d67f34c4534cec7010a11d03e6cf7ee67c27296a6359ca9595 \
    cf0c9e8e8c2f30674c2bd37de57e4f63469bb34a264c43c3bb7f1400c0ec8547 \
    state62.py depth62.py state97.py observe97.py tap69.py attach126.py row64.py route127.py shadow126.py chain109.py fia110.py read109.py cycle32.py overlap29.py state127.py hhk123.py
owner "$r/tw127-ragged.BtdujHsI" 2f525c3ccb6931da82fa42a9d51045ad1c62d6592eaad7475cfe4a29277ae943
J="$D/tw127-active.9L294e92"
pin "$J/start" 86086a4f5a12a372d9fe9df9fa8dff9dd6cf7a77b37f114c712518ea0e2ac298
pin "$J/evidence" b521ad71a015db5830c677f2e7626d16de87e65195eddbacc81512a19eef5bd2
grep -qx '2381491 706350827' "$J/relay127/identity"
(
    cd "$J"
    S="$D/tw60-state.9idZHFgG"
    N="$D/tw42-free.HZhvNSCt"
    P="$D/tw47-proof.a1Rl7FRR"
    export Q38_S62_ASCEND="/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/rootfs/vllm-workspace/vllm-ascend/vllm_ascend"
    export D ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
    entry=(env PYTHONPATH="$S:$N:$P:$D/tw19wd:$D/tw22paper" python3 -B "$J/state127.py")
    args=( "$D/pressure02")
    rejected "$J/audit.json" "${entry[@]}" audit "${args[@]}" "$r/tw127-ragged.BtdujHsI"
)
echo "S127 Q32 B-only diagnostic rejection reproduced"

X="$D/tw127-read.Us2I0fGE"
verify tw127-read.Us2I0fGE 64f1b9ecd47b1b4958822c51a9666022396a44b31f4cffe4bcb001092578398c
H=cf0c9e8e8c2f30674c2bd37de57e4f63469bb34a264c43c3bb7f1400c0ec8547
pin "$X/read126.json" 1b16eba1dc4a243fe32ce1fb030220f026278ede21d3b41c4b54f690c28b3103
pin "$X/budget126.json" 5bfe96507660680eb39c5c995e163b56883ac5de5481ed5d8561766babfa1ce9
pin "$X/chain127.json" 55a15a2a7b1397ffbac0ac4830b54cdae286ae370bbdf4fcc926ab3cbacc2393
pin "$X/tail127.json" 787e17be5186d5f737f5f9f303955e27be4698c0b291be5dc5a1acdec5dcf8fc
(
    cd "$D/tw19wd"
    export PYTHONPATH="$D/tw19wd:$D/tw22paper:$F"
    for key in read126 budget126 chain127 tail127; do
        if [[ $key == chain127 ]]; then
            export PYTHONPATH="$J:$D/tw60-state.9idZHFgG:$D/tw42-free.HZhvNSCt:$D/tw47-proof.a1Rl7FRR:$D/tw19wd:$D/tw22paper:$F"
        fi
        cmp "$X/$key.py" "$F/$key.py"
        python3 -B "$X/$key.py" "$J" "$H" | cmp - "$X/$key.json"
    done
)
echo "S127 cycle, budget, chain and tail verified"

verify tw127-sample.wZbrKWBg 139acd002a7bfb4f0a06592355315c7bbedd332af6d70f4f459f98fe57b03a62
(
    cd "$D/tw127-sample.wZbrKWBg"
    for f in *.py; do cmp "$f" "$F/$f"; done
    pin report.json ffd4dc2907f08989f6d09d071cec136d39d60c15a85b9c36df645041898ccb09
    PYTHONPATH="$D/tw127-active.9L294e92:$D/tw60-state.9idZHFgG:$D/tw42-free.HZhvNSCt:$D/tw47-proof.a1Rl7FRR:$D/tw19wd:$D/tw22paper:$F" python3 -B sample127.py "$D/tw127-active.9L294e92" cf0c9e8e8c2f30674c2bd37de57e4f63469bb34a264c43c3bb7f1400c0ec8547 | cmp - report.json
)
echo "S127 all six diagnostics verified"
verify_tp() (
    local num=$1 J=$2 O=$3 tool=$4 launch=$5 owner=$6 plan=$7 audit=$8 want=$9 ident=${10}
    shift 10
    cd "$J"
    pin launch.sha256 "$launch"
    sha256sum --quiet -c launch.sha256
    for f in *.py *.sh;do cmp "$f" "$F/$f";done
    grep -qx "$ident" "relay$num/identity"
    grep -qx "$want" "relay$num/exit"
    grep -qx "$want" audit-exit
    pin "$O/SHA256SUMS" "$owner"
    (cd "$O";grep -qx 0 exit_code;sha256sum --quiet -c SHA256SUMS)
    pin audit.json "$audit"
    set +e
    bash "${tool}_owner.sh" audit "$D" "$plan" "$O/results" "$@" | cmp - audit.json
    codes=("${PIPESTATUS[@]}")
    set -e
    [[ "${codes[*]}" == "$want 0" ]]
    echo "$tool evidence verified"
)

verify_tp 128 "$D/tw128-nz.YT8Xdpua" "$r/tw128-p1.SAcLCLQd" trial128 \
    d06f8a46c57b145f1b926255b7397cd0b9148082c8084430044ddd488e149e74 \
    d87ac6c8ccbd7a4e82839e928d23e703c7db7ea4150c6809d7cd76cb8d834648 \
    fdae4cc497e46faaca37d17d4e77efa30177b248276f7203ef470336ce8d7d5a \
    79fe8308e36a611f2f6aedb9381d0a8b2520c9b722436594d0c5aa376a0512c6 \
    0 "2381826 706359524"
verify_tp 128 "$D/tw128-hold.LgWxcHFU" "$r/tw128-p2.e6Wna66x" trial128 \
    1bc39abac68ab9294fb17e7ef0b9e039342bf38cfd3c3713b6fb0d2f7820c9c6 \
    f754843e9ee60c8b78f9967181201033b069b27dff83ce7b16b14d4e388a36a3 \
    e233a5157a5f4166b652b52d2d9bc816c7d4e3764a64ca06f2a2d93b94a27ba6 \
    311b3467d5ed1bc0b6fa4000e5a0cb2045413217cbb33fc4bb5181f486828c42 \
    0 "2386000 706495705" "$r/tw128-p1.SAcLCLQd/results"

J="$D/tw129-ffn.wyzsv71G"
verify tw129-ffn.wyzsv71G 3cee7120f169794a9258b6e523d0e0a8b599aa7c0533956ca37706b63df75bdc
cd "$J"
sha256sum --quiet -c external.sha256
pin crc.sha256 bd73735ee827e369136d2580da941660440b69f4a33b1a681ccaa8535e45e920
sha256sum --quiet -c crc.sha256
for f in native129.py prepare129.py worker129.sh relay129.sh adapt129.py evaluate129.py xy_crc30.py xy_posix30.py;do cmp "$f" "$F/$f";done
grep -qx '2384111 706427814' relay-cal/identity
grep -qx 0 relay-cal/exit
owner "$r/tw129-cal1.physical-2.JtuQ5PsW" 121a521629015d6f976e5934c604083249e4425b2843714322fab67dad98c03f 0
grep -qx '2384384 706431561' relay-crc/identity
grep -qx 2 relay-crc/exit
owner "$r/tw129-crc1.physical-2.FxEfcNzt" a198ad55ebc47f28607ca77dc9fa8c1102dbe31aaab6b96e2b00972b0b27679d 2
cmp "$r/tw129-cal1.physical-2.JtuQ5PsW/campaign.json" campaign.json
pin crc129/xy-inputs.json 8b36c2c92f0edf5b42597e35b9ad6aff0c661fb6a0acbbe91c10c82039bf6ef3
pin crc129/xy-summary.json dd8450512cdafe921b30c30d9fc96704b0db9af13670cc8ff302daf189a2946e
pin crc129/optimization-result.json 8cf98c2fd9b6ed39f78a578ac6dc6ddf7060dce543e518034721348b0730edb4
pin "$r/tw129-cal1.physical-2.JtuQ5PsW/stdout.log" 7f5f65284ef499ea1d34a530c8bf717bb971cfa653b213284633b01c2d4e3df9
pin "crc129/commands/919c6e3ce4ed434e9430a55ecbc5e5f1/stdout.log" 946b0abbeaf24fde5619c872bcf99beef6da3d0cfd5f220ab89ffba53d7285aa
pin "crc129/commands/2c1ece68e74b42d79ec729d7a768e3bb/stdout.log" 0604540e2872d721ac5f25a0a41f5d438969b62e021410bee2a02bac03d91489
pin "crc129/commands/257a5eaf9c8c4f69a7b21da4cf63bb67/stdout.log" fb6a3958d046a8ab72b9a4bc42a0e23505c4f1fa59d499638811ff79f8d9d4f5
pin crc129/commands/b67b50cf87cf4ca5963ab3266adb127e/stderr.log a43f2365c4a8e0775f59a1319037044d84bd94eb3b27f85f2a7e9593572e597f
grep -Fq 'LLVM ERROR: Unknown PIPE!' crc129/commands/b67b50cf87cf4ca5963ab3266adb127e/stderr.log
pin crc129/commands/f186e3bf90bb4aee9f67cf7dfc508299/stderr.log 7ca22daeadd502c5050e41762843ca338bc4645be4ea4dd8673b868273a52624
grep -Fq 'LLVM ERROR: Unknown PIPE!' crc129/commands/f186e3bf90bb4aee9f67cf7dfc508299/stderr.log
python3 -B - <<'PY'
import hashlib, json
from pathlib import Path
import adapt129
pins = json.loads(Path("variants.json").read_bytes())
assert set(pins) == set(adapt129.VARIANTS) | {"native"}
for key, digest in pins.items():
    src = (Path("src") / key / "xy_linear30.py").read_bytes()
    assert hashlib.sha256(src).hexdigest() == digest
    assert src == (Path("native129.py").read_bytes() if key == "native" else adapt129.render(key).encode())
summary = json.loads(Path("crc129/xy-summary.json").read_bytes())
assert summary["verified_publication"] == "8cf98c2fd9b6ed39f78a578ac6dc6ddf7060dce543e518034721348b0730edb4"
assert summary["winner_is_baseline"] and summary["requested"] == summary["submitted"] == 4
assert sorted(x["state"] for x in summary["candidates"]) == ["failed"] * 4 + ["succeeded"]
PY
echo "S129 CRC, rejected kernels and native winner verified"

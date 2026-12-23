#!/usr/bin/env bash
# Original yyp host only, no device reservation, no service.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONOPTIMIZE
F=$(realpath -e "$(dirname "$0")")
D=$(realpath -e "${1:?original evidence directory}")
r=$(dirname "$D")
pin() { echo "$2  $1" | sha256sum --quiet -c -; }
verify() (
    cd "$D/$1"
    pin launch.sha256 "$2"
    sha256sum --quiet -c launch.sha256
    for f in *.py *.sh;do if [[ -f $f ]];then cmp "$f" "$F/$f";fi;done
)
X="$D/tw130-read.vD96yenF"
verify tw130-read.vD96yenF e9e712ac9abb1e95a3d2e81987b6b9d8705715b044e6eb325adaa844b35770eb
pin "$X/day.json" 1ddadbda56af342e562198ff3e1eff26c22a9d25f4ff624f7ae7093eccc46e84
python3 -B "$X/window130.py" "$D" | cmp - "$X/day.json"
verify tw130-clock.blgIudEQ f8304956fb26693363135796c64cf4c8f0af36cda94f82db05fa6c7e2a002fd5
J="$D/tw130-clock.blgIudEQ"
pin "$J/report.json" 6bf389e0c56194c86264db40f232a9f4341a12e3d0321d5fb0321c109be5fbe6
python3 -B "$J/cost130.py" "$D" | cmp - "$J/report.json"
echo "S130 day and startup totals verified"
verify tw132-bound.P1iVpTI8 5142ecb57a1eb52eb7debe1f3f88a9eb71d2edce3174e661a3699a4b5395c5e9
(
    J="$D/tw132-bound.P1iVpTI8"
    cd "$D/tw19wd"
    export PYTHONPATH="$D/tw19wd:$D/tw22paper:$F"
    pin "$J/report.json" 31208f0e04b050d61a34712a41318e3bf4e082e55ee4a8bcf2b33501082f375d
    python3 -B "$J/bound132.py" "$D" | cmp - "$J/report.json"
)
echo "S132 communication and compute budget verified"
verify tw130-live.YAUDl1pO 0ae9159cabcc1a3e61e8b588baed2777350cc3b791828f64b5aa36127a5dcc35
(
    L="$D/tw130-live.YAUDl1pO"
    T="$D/tw130c32.YAUDl1pO"
    tag=tw130-v1
    owner="$r/tw130-v1.RHHweQw0"
    cd "$L"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
    grep -qx '2388084 706618346' relay130/identity
    grep -qx 2 relay130/exit
    test "$(awk '{print $1,$22}' "$owner/owner.procstat")" = '2388134 706618474'
    grep -qx 0 "$owner/exit_code"
    pin "$owner/SHA256SUMS" 94ddf7753ad197c1195bd3c6b0b70586a6c02084b23cf15ecbcec40b50c34822
    python3 -B "$L/site130.py" check "$D/tw26c32" "$T" | cmp - plan.json
    cd "$T"
    grep -qx 2 "$tag-http-exit"
    grep -qx 0 "$tag-coverage-exit"
    sha256sum --quiet -c - <<'REPORTS'
59df26706e79397eb290e1dd469b5b01642d082993410d186f098f7434ece455  tw130-v1-audit.json
ec6580c2dc97b61ecd22a69241a84516e79ff6714b185b40db98e6163ad28472  tw130-v1-coverage.json
0862e28c5952f4a708e17809c57d291ad092ccb11d8be6c8e76e28ca59a1f37a  tw130-v1-extra.json
9a46d16a0b5716103f51f45f396d03ab8a7ef7f11299f61d394b001c383d5bc2  tw130-v1-plan.json
28cbf93d64cbb481e160c10150b4e1ef692a64e03fc8a002208c4374aa78b7ac  tw130-v1.json
6b8a977800fc22cb3277fff06f04cdc670693ab7db30ba81ad7f059bac337e7d  tw130-v1.RHHweQw0.evidence
REPORTS
    list="$T/tw130-v1.RHHweQw0.evidence"
    (cd "$owner"
     sha256sum --quiet -c SHA256SUMS
     sha256sum --quiet -c "$list"
     find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum | cmp - "$list")
    python3 -B mp_run.py plan "$D/pressure02" verify.json | cmp - "$tag-plan.json"
    set +e
    python3 -B audit_mix.py "$D/pressure02" verify.json "$owner" | cmp - "$tag.json"
    codes=("${PIPESTATUS[@]}")
    set -e
    [[ "${codes[*]}" == "2 0" ]]
    python3 -B audit_live.py "$owner" "$tag.json" | cmp - "$tag-audit.json"
    python3 -B vtc22_audit.py "$owner" "$tag-audit.json" | cmp - "$tag-extra.json"
    python3 -B "$L/site130.py" coverage "$D/tw26c32" "$T" \
        --reports "$owner" "$tag-audit.json" "$tag-extra.json" | cmp - "$tag-coverage.json"
    pin "$X/report.json" eebd03015ee52a5bcef3718386343b6725313bbc74ba3b85e6036dcc14c5e9ae
    python3 -B "$X/read130.py" "$D" "$owner" 6b8a977800fc22cb3277fff06f04cdc670693ab7db30ba81ad7f059bac337e7d | cmp - "$X/report.json"
    echo "S130 simultaneous Q32 HTTP rejection and partial dispatch verified"
)

verify tw130-first.glMq8bPE 3ff42d5ad6e535c355e71d70ce4797a736249446f03572d9f433df046c5cd06f
J="$D/tw130-first.glMq8bPE"
pin "$J/report.json" b6ef3b13bdceee0b8f8bffc362f07e0c0c725452010c1fc20150ebb50791cc0c
python3 -B "$J/first130.py" "$D" | cmp - "$J/report.json"
echo "S130 decode timing bound and seven observed controls verified"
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

verify_tp 131 "$D/tw131-rows.kGzzKWgW" "$r/tw131-p1.CLb4Aztl" trial131 \
    e5975721afbd7cebe4f9285a4a06286a679baf45dedccb12180fd272598a449f \
    cd9d548498129f1f8795d536a727b9bb806ac80c47c6adfad801a4dbab694956 \
    9762070849e78ed639595dea05545d76477e5b757715f1d2acc38ce0caa663bf \
    fe51f4705237571a0f81a1ffc70c94fac63d6a42083eb432eede1b872ffbb16f \
    2 "2390339 706635316"
verify tw133-slots.tU8cpSlA 00509e980277ead54661239db4bd4a3a846524a40dc6a352e17aa9e23581f984
(
    J="$D/tw133-slots.tU8cpSlA"
    pin "$J/report.json" bde962fb550d9387f2bf78795914099830e1aaef4307b9a52cf744c66e0bbe07
    python3 -B "$J/slot133.py" "$D" | cmp - "$J/report.json"
    echo "S133 verified"
)
verify tw134-contention.lrrYaymP d8d484cd6c1d901d84fcf71f8a047e11190f8bde7963101d37f985e417b3b5c6
(
    J="$D/tw134-contention.lrrYaymP"
    pin "$J/report.json" c21b46ab2a98cf9ae540bd686f8201327a370b85e49b278f4a7bd1e3a315d276
    cd "$D/tw19wd"
    export PYTHONPATH="$D/tw19wd:$D/tw22paper:$F"
    python3 -B "$J/contention134.py" "$D" | cmp - "$J/report.json"
    echo "S134 verified"
)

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
    (cd "$1"; sha256sum --quiet -c SHA256SUMS; grep -qx 0 exit_code)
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
stage tw97-trace.NrxtMQtc 97 \
    46fede20298850622c3b55c62c4a66abf6b57534f95bfd6137a10d64504858d6 \
    119867a7c352cc1d5ac4d7c96a3227051bae76d7faf5fcac647ac06dc1440ad4 \
    observe97.py state97.py tap69.py
owner "$r/tw97-shadow.F0xQenji" caf4558f81db4dab96caa955303f16789d995559ffc9f12273223e7f330167d6
report tw97-eval.ToI64nxi 8d71115242a16d053350dee7ac7219926dc23a188e26697ac886d5f6e4e605a1 \
    python3 -B "$F/read97.py" "$D"
echo 'S97 trace and head comparisons reproduced'
report tw98-sense.jfdHJKb2 090ddf85f0a9cc80123305c1e19be0e6fa8358a3cf7c80e0344d0915511c8d2f \
    python3 -B "$F/match98.py" "$D"
echo 'S98 gap sensitivity reproduced'
stage tw99-split.qE6JpoYV 99 \
    5b95cae93eaadc05631f62ab90bdb623a7e0b74f92bc336b300d3875a4f926de \
    0fbb70ed002766a836a3e871d078ea1cfa16fd457d262a5d1f959b7bc75d4990 \
    split99.py split99_owner.sh
o="$r/tw99-p1.CGcmppQi"
owner "$o" 439634ab124907eb4c7dd9e338b68a53762d185fe6f4434c79729c27dbe945e2
(
    cd "$D/tw99-split.qE6JpoYV"
    bash split99_owner.sh plan "$D" | cmp - plan.json
    set +e
    bash split99_owner.sh audit "$D" \
        b73ac7096264168254473cc7a5b659dac0d55512cc8e272b8d8c3425152d71f3 "$o/results" | cmp - audit.json
    rc=("${PIPESTATUS[@]}")
    set -e
    [[ "${rc[*]}" == "2 0" ]]
)
echo 'S99 exact checks and timing rejection reproduced'
stage tw100-head.6hbE8JKM 100 \
    c2b8e34fec18ab687856b97296fed75ad7dc0b30fc57ea3652c8ad166059786c \
    8ce9710d5e655d5bf8b18b09ab1cada4e72d50fdfc21a1699868f1d998918a3a \
    state97.py observe97.py tap69.py state100.py heads100.py
owner "$r/tw100-h1.1QovV50I" 6b95a633bc8272d6188ec768a232cb2b52dc1be3980c3a5b465e75efb43a1586
report tw101-six.NPniLibU 24fa1316141fc626f6d6c50ff9a72571d8c69f90fed1eb8b28573f4abc96b1fa \
    env -u PYTHONPATH -u PYTHONNOUSERSITE ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -s -B "$F/cross101.py" "$D" six
echo 'S101 six-way state comparison reproduced'
report tw101-seven.7nYaQjDM 104b029bd75f38fc32dc776d41b27b320cfc85fa0f725f0f274d86c6cffb3993 \
    env -u PYTHONPATH -u PYTHONNOUSERSITE ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -s -B "$F/cross101.py" "$D" seven
echo 'S101 seven-way state comparison reproduced'

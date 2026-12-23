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
verify tw111-wire.aFYBMs45 b291e525f8a64b138382f982488dd3f3cb08e4b9f44ba3317233bc66adb59949
pin "$D/tw111-wire.aFYBMs45/report.json" 094e1bce302117851c8e3a8857b4026da0e50ed4d7e838fbee94a49400cb10d4
cmp "$F/wire111.py" "$D/tw111-wire.aFYBMs45/wire111.py"
verify tw113-ranges.1CL95PYu 8425ba0c2d9741acdf11d94289887bb2de01ff253c8a53902941fc0c52d89e22
cmp "$F/range113.py" "$D/tw113-ranges.1CL95PYu/range113.py"
report tw113-ranges.1CL95PYu 1d7fe8f1a3b799f70c4de49f2200d6231a222cbb220155ea66e6ca0087b54d04 \
    python3 -B "$F/range113.py" "$D"
echo 'S111 historical loopback sealed. S113 row intervals reproduced without model traffic.'
verify tw112-limit.FMV4WFVt 13abfca725d62529a8c53e949f522fb57dfab130a305bc0feac277cb63b60f25
j="$D/tw112-limit.FMV4WFVt"
for f in fia112.py relay112.sh worker112.sh;do cmp "$F/$f" "$j/$f";done
screen() {
    local i="$1" o="$r/$2"
    owner "$o" "$3" 2
    pin "$o/fia112.json" "$4"
    PYTHONPATH="$D/tw75-fia.lKVb3pqE" python3 -B "$F/fia112.py" audit "$i" "$o/fia112.json" | cmp - "$j/relay112/audit-$i.json"
}
screen 0 tw112-f1-r0.physical-2.tS5iiO1X \
    886a364dd8839470059ec2d29468c46d723e75b039ee0303cbea4bf2321074da \
    58536a9bf7069a724119198df7d6f3c815801b42d7d45ce842846b6f402f9040
screen 1 tw112-f1-r1.physical-3.rZnQBHA0 \
    44679444c833a472b44e93020845bd0043be5d072373caa8f083043c764a7b1f \
    8ce9d8195fd3a1df1d9acd4ab8f99e6534bced39c73188c19a444669b1ee0c0d
screen 2 tw112-f1-r2.physical-4.rqwa8ioQ \
    39e4cbe15ca08439f458ae1904de430791f973b140b77512ed70c45ab53b9713 \
    0932cbdab8f8ce8cdd08b91fc1f0fecc59f30497298664d398477d4146718a04
screen 3 tw112-f1-r3.physical-5.XKn64RaQ \
    312e612c1b4d47fa692030460ce3119696f8afb9e2c6a9e3a836461a0e266472 \
    ce7578d1c2f58293ee0df52d6a5be2add1bec0791a28a5fd611009541cf71ea9
echo 'S112 all four numerical rejections reproduced'
stage tw109-chain.rJTTzjiN 109 \
    8989df6e39af4daaf87796032e9ffc97d1bcded5d5c54959b01201cfdf7acd65 \
    8b7b59ac04c9cd86c23fe859bdeae0c88615b89b5d47862050587207306d4fa4 \
    state97.py observe97.py tap69.py state109.py chain109.py fia110.py
owner "$r/tw109-path.lFYJ3Whc" 3e9d900a898da77671650b985a0deea26a1d0b212f1102063ade165a2690a1ca
pin "$D/tw109-chain.rJTTzjiN/start" 85b47c52b1c73d7abb95175fa04d90b79ccaddced04414d301fc8e191129b0fe
pin "$D/tw109-chain.rJTTzjiN/evidence" 05f81ad42351c5e6f129b44898e4d654d53a598ce2c2e9d839fc0f6c6e19a59f
verify tw109-read.jFNwHaah ce422b950c6941cf27d31aa4138a95914b2aaef93e185d22c69ea82eaf1f3683
cmp "$F/read109.py" "$D/tw109-read.jFNwHaah/read109.py"
report tw109-read.jFNwHaah 8c9c1b9aa929c3c7380dd2eb8dfddd326f3ff420f61de53623648de37cfdc209 \
    python3 -B "$F/read109.py" "$D/tw109-chain.rJTTzjiN" 8b7b59ac04c9cd86c23fe859bdeae0c88615b89b5d47862050587207306d4fa4
echo 'S109 chain and S110 mixed FIA comparisons reproduced'
verify tw115-mode.DvzvAaiK 67d8aee6f4fcc348e66813eced81354e97935dcf23e1dbc4544732f05b593ca9
j="$D/tw115-mode.DvzvAaiK"
for f in fia112.py fia115.py relay115.sh worker115.sh;do cmp "$F/$f" "$j/$f";done
mode() {
    local i="$1" o="$r/$2"
    owner "$o" "$3" 2
    pin "$o/fia115.json" "$4"
    PYTHONPATH="$D/tw75-fia.lKVb3pqE" python3 -B "$F/fia115.py" audit "$i" "$o/fia115.json" | cmp - "$j/relay115/audit-$i.json"
}
mode 0 tw115-f1-r0.physical-2.u6yHFhJb \
    7c24409d5d2c73c3d8c53e189ba7fb15c20fe3bfde3589f62d974bfa69068baa \
    827fcd84a3d6dcf85ce7e41ce0354532ed5d9430aebf1d2e2b9fbee76ac40e0f
mode 2 tw115-f1-r2.physical-4.XXNIVx8f \
    e2fdd1ff78b78e67221d554c3d6999d0398903d1665616b764927bc211456b50 \
    4501132db4c53f8ae271831cd4597e26dfee9e12aa9c574c2ea0113ecb804bab
mode 3 tw115-f1-r3.physical-5.OUsco90g \
    05840d62fd46646016e5a6b47355f3881d077b7b7776c8ef3c8b834bce8ef3e0 \
    1982e0a558e993e21ef5681461f24b616fd0422f0749f9e0ba8f5f4c12d4ff12
echo 'S115 isolated torch deterministic requests reproduced'
verify tw114-ready.KQGLbOFN c53e31e31278f4af7df16113a6fe91e119df96eb78c1cc93c12093fdb2f94e07
verify tw114-admit.oOsmSNvz ce7a2f3c6887cb1b9676941da3d034200da6e87f436d411cf79630ca954753f2
for f in ready114.py entry114.py relay114.sh;do cmp "$F/$f" "$D/tw114-admit.oOsmSNvz/$f";done
echo 'S114 launch and protocol preflight pins only. No inference credit.'

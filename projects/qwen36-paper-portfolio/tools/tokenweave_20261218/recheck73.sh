#!/usr/bin/env bash
# Read-only on yyp. Do not start a new MAIN owner from this script.
set -euo pipefail
D=$(realpath -e "${1:?original evidence folder}")
F=$(realpath -e "$(dirname "$0")")
r=$(dirname "$D")
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
K="$D/tw69-fia.vaTsC2S9"
A="$D/tw71-focus.inndF8Hg"
J="$D/tw71-cycles.6JbWRMQw"
W="$D/tw38-oracle.PYEzbwtI"
L="$D/tw66-lead.emgaNn6f"
sha256sum --quiet -c - <<CHECK
a413ab917163df8ee318a0e83f748315625352c9e0abbfe0dbbf49caa6b9c936  $K/launch.sha256
49d5ff61d51eecb11cdbf7f9d49f2ab0f4232c0b08fff2c6367dc9c96832b486  $A/launch.sha256
52c0ef26448b1b2fc3dc08e0f1809765f25d063547f42ebb7dee67377b972723  $J/launch.sha256
CHECK
for folder in "$K" "$A" "$J";do
    (cd "$folder" && sha256sum --quiet -c launch.sha256)
done
for name in reread71.py focus71.py;do cmp "$A/$name" "$F/$name";done
for name in entry71.py render71.py cycle71_read.py relay71.sh;do cmp "$J/$name" "$F/$name";done
export PYTHONPATH="$K:$D/tw42-free.HZhvNSCt:$D/tw47-proof.a1Rl7FRR:$D/tw19wd:$D/tw22paper"
grep -Eq '^(0|2)$' "$K/relay69/exit"
for tag in tw69-f1a.DwFzXn27 tw69-f1b.rzj14RAU;do
    (cd "$r/$tag";sha256sum --quiet -c SHA256SUMS)
done
python3 -B "$A/reread71.py" "$D" | cmp - "$A/report.json"
echo "Q32 audit reproduced"
cd "$J"
export PYTHONPATH="$W:$D/tw19wd:$D/tw22paper:$F:$L"
entry=(python3 -B "$J/entry71.py")
"${entry[@]}" plan "$W" | cmp - plan.json
"${entry[@]}" control "$W" | grep -Fxq '05de29a0d04c645d84af0ca1d65f26dee068939fc865b02107423647b12e4e71'
echo "Q64 plan and original A reproduced"
grep -qx 1 relay71/exit
cmp relay71/exit Bobs.exit
X="$D/tw71-read.ziXfSYq9"
owner="$r/tw71-c64.iDbdnObf"
cmp "$F/recover71.py" "$X/recover71.py"
(cd "$owner";sha256sum --quiet -c SHA256SUMS
 sha256sum --quiet -c "$J/Bobs.evidence"
 find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | cmp - "$J/Bobs.evidence")
export PYTHONPATH="$J:$PYTHONPATH"
python3 -B "$X/recover71.py" "$D" | cmp - "$X/report.json"
echo "S71 observer rejection reproduced. Only the diagnostic was recovered."
Z="$D/tw73-screen.opOprF8V"
for name in residual73.py screen73.py;do cmp "$F/$name" "$Z/$name";done
echo "afcbba6952486c9d656f9b6d2c7a6f0a3bd2e93554253429b49c514221d84c95  $Z/report.json" |sha256sum --quiet -c -
cd "$D/tw19wd"
python3 -B "$Z/screen73.py" "$D" | cmp - "$D/tw73-screen.opOprF8V/report.json"
echo "S73 residual budgets reproduced"

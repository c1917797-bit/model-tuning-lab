#!/usr/bin/env bash
# Read sealed S57 owners on yyp. Does not launch a server or execute model output.
set -euo pipefail
D=$(realpath "${1:?pass the yyp paper experiment directory}")
[[ $(id -u) == 2101 && "$#" == 1 ]]
unset PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
J="$D/tw57-smoke.ATHyNeBk"
K="$D/tw57-score.Zx84p9Dh"
Z="$D/tw57-wave.aLK32xm9"
F="$D/tw57-first.Pf6B80zk"
cd "$J"
echo "725c2eac984fde555f2e40e5b0dff31b65a067958f2f1329d323619314a07dfc  launch.sha256"|sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
grep -qx 0 relay57/exit
sha256sum --quiet -c - <<'EOF'
5f9380004f593ee8453e5c023e689b0272d1f435c4eca51414358b5f10c78e8f  A.json
a680905adc545f647583727e9bcb625436d0e3e0082f9d2013d3b2d300f31ee0  B.json
94f12c3b2460ef9fa2f50bd3e87b0f9199067886cbed93aa40388973ac3b353c  tw57-q1a.dmmwPFsq.evidence
7eb8111998a216c240069dd02e56d9f411f10a7bcdb98c4419f80265d2dbb981  tw57-q1b.bEl6IHj1.evidence
EOF
python3 -B smoke57.py plan "$D"|cmp - plan.json
for role in A B; do
    owners=("$(dirname "$D")/tw57-q1${role,,}".*)
    [[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
    owner=${owners[0]}
    python3 -B smoke57.py audit "$D" "$role" "$owner"|cmp - "$role.json"
done
cd "$K"
sha256sum --quiet -c - <<'EOF'
50a6c565d44feb776ce3123bc3f62a66cfd56d957b4809ba647732edf77e38fe  smoke57.py
20ff261b678e30649b496eeb7b8f8b622d50b307173c815f7e18b2ac8934adb5  score57.py
08da97a7a4a4fb08d148a234868ed0ebb225c0ac1ddc8ab3d426a604a1c8f42b  he57.py
a4ff01101c7af451b9c370f482ae06d6aa78dc63ef8f4491f336ba4279333f68  launch.sha256
592a2236528b025d251c11cf3408f3de377e8d3b8b4c7acb5a99a24217b2ffa0  B.json
a397a423d4f285e5e426936c2649c9cb92c4ea21bcd6a7f74fba1d54af748183  A.json
0737967bff9045a16d44ea599256b77f714b278001eb59c8d77cb0ec1ff0bf64  compare.json
EOF
sha256sum --quiet -c launch.sha256
/usr/bin/python3.11 -B score57.py compare A.json B.json|cmp - compare.json
cd "$Z"
sha256sum --quiet -c - <<'EOF'
66945b3ec4b5bab3fe05b8af9c7cbcaf2942ab5e46a7607b7f6d43b98587b9fd  compare_wave57.py
f34f9b4b1e486084033e10c2ffe9e392e148f5ce314150b4f7f6ae352eb0665a  wave.json
EOF
PYTHONPATH="$K" /usr/bin/python3.11 -B compare_wave57.py "$D"|cmp - wave.json
echo smoke57-summary-and-wire-ok
cd "$F"
sha256sum --quiet -c - <<'EOF'
5571f9e87aaa1f67b9d3983e2155ca0bdff967de29de53a7539ca730adec5bcf  first57.py
7242bf372be37dc2427a1862d6b1064ca60d2d331b346d4586adf27fd6e5e600  full.json
EOF
python3 -B first57.py "$D" |cmp - full.json
echo first57-ok

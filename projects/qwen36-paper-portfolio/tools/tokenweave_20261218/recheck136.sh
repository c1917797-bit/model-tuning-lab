#!/usr/bin/env bash
# Read-only postflight. No inference and no execution of generated answers.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
D=$(realpath "${1:?evidence root}")
J="$D/tw136-qual.c49QN4Db"
K="$D/tw136-score.28DHMoUc"
cd "$J"
grep -qx 0 relay136/exit
sha256sum --quiet -c - <<'EOF'
b431750d20c3caac6df5d72d46c8053cddace8ea17eefcc99c7032adb86515bf  launch.sha256
6c23f288ce554eb972c8b91827d528b51be39552288b7c5de84d38b1c16dc5f4  tw136-q1a.1gYPZ6EG.evidence
b687eada80c9217bee07233eeede3cfb8a582bc276f852a281d29b7a9afcf8cc  tw136-q1b.Z7Xk24nd.evidence
bef334bbcf6531766005f5a72498c78f8c83418fa222b4b0740954257d3ce379  A.json
94975c5d67c69cae4b04402ae2d5ad6a53d724227c220d44413424ffb85ddf1a  B.json
EOF
sha256sum --quiet -c launch.sha256
python3 -B quality136.py plan "$D" | cmp - plan.json
for role in A B; do
    owners=("$D"/../tw136-q1${role,,}.*)
    [[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
    owner=$(realpath "${owners[0]}")
    (cd "$owner"; sha256sum --quiet -c SHA256SUMS; sha256sum --quiet -c "$J/$(basename "$owner").evidence")
    python3 -B quality136.py audit "$D" "$role" "$owner" | cmp - "$role.json"
done
cd "$K"
grep -qx 0 grades/exit
sha256sum --quiet -c - <<'EOF'
665ce006ce72cd98d09cd614267f08502654d9b5472a4f80e290ae0925029ae1  launch.sha256
fbb91c2fa56798813c209b00f12c858e4bb0f85d8953dc42ef2f3c32cae05721  grade136.sh
268de1c8a5100677ac2141e0225803db9fd21d7a905ede2181f139c21532d258  grades/results.sha256
EOF
sha256sum --quiet -c launch.sha256
(cd grades && sha256sum --quiet -c results.sha256)
/usr/bin/python3.11 -B score136.py wire "$D" | cmp - grades/wire.json
/usr/bin/python3.11 -B score136.py compare grades/A.json grades/B.json | cmp - grades/compare.json
echo S136-readback-ok

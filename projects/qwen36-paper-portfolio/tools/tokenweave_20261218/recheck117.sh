#!/usr/bin/env bash
# Read-only. No MAIN acquire, torchrun, service, or new measurements.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
F=$(realpath -e "$(dirname "$0")")
D=$(realpath -e "${1:?original evidence directory}")
r=$(dirname "$D")
pin() { echo "$2  $1" | sha256sum --quiet -c -; }
verify_tp() (
    local num=$1 J=$2 O=$3 tool=$4 launch=$5 owner=$6 plan=$7 audit=$8 want=$9 ident=${10}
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
    bash "${tool}_owner.sh" audit "$D" "$plan" "$O/results" | cmp - audit.json
    codes=("${PIPESTATUS[@]}")
    set -e
    [[ "${codes[*]}" == "$want 0" ]]
    echo "$tool evidence verified"
)

verify_tp 117 "$D/tw117-band.fJ2Pk1oT" "$r/tw117-p1.43yQKG6O" trial117 \
    6a6c5c306e2dfe7d9a902210373f0e6bd65d270dd601af1260b3e128832391e6 \
    9de991d7a3e1413fa03cbf8d858179b7832d0bd08fadafa064b60893cd97bf09 \
    c90080c3d6431fce5ff1a126ab3ceabc8beb7683f306ada2a39ec573c81ada30 \
    77cc61330ca8d0a7b7fd4c4bf43c2d98c08def5a9c55d7ff7721aa37804ab553 \
    2 "2369437 705898850"

cd "$D/tw118-tail.PEkRePN4"
pin launch.sha256 161d32cf1ec7785776d4b15c27322f271b59acde409359ed11d4591aa2b0a5bf
sha256sum --quiet -c launch.sha256
for f in *.sh *.py;do cmp "$f" "$F/$f";done
grep -qx '2369915 705916560' relay118/identity
grep -qx 2 relay118/exit
verify_fia() (
    local rank=$1 O=$2
    pin "$O/SHA256SUMS" "$3"
    (cd "$O";grep -qx 2 exit_code;sha256sum --quiet -c SHA256SUMS)
    pin "$O/fia118.json" "$4"
    pin "relay118/audit-$rank.json" "$5"
    PYTHONPATH="$D/tw75-fia.lKVb3pqE" python3 -B fia118.py audit "$rank" "$O/fia118.json" |
        cmp - "relay118/audit-$rank.json"
)
verify_fia 0 "$r/tw118-f1-r0.physical-2.8aKPvRZC" \
    360dbf624dd91d7424b0456c9fb49bbf462435302ce867f8d34efcfcadd92487 \
    1f3834af9df74998c7a99633eea84ba0345d524e92576c27f15ae73a7cc1223f \
    6d2504acecb0b54349268c3d1c11ccd601b706bd353a0e0af7f4090fe6e31c65
verify_fia 1 "$r/tw118-f1-r1.physical-3.qsiQMUyy" \
    58fc06c0f50578c8d6cd60d1a33c539370254f6cd24cbcf6f1ac5b22fa741545 \
    9e574f3a0fb6e15cd9dd206a8977443b839d2a628fc9bdb9cad56ef7a1136cf2 \
    73c8288c2282e3bf72210d198021ab888dd58b87746ba97c3eb061b9cc54365a
verify_fia 2 "$r/tw118-f1-r2.physical-4.ZYaCdVBA" \
    226895993d43c1d3feeeb054a6f63cd242aad3b3b02a4c9c1ebfd39890a54650 \
    989b1f24ec67ee590fd4c4ac49ba9c067679b5873cfadf625b8ff83ec6ce9c92 \
    d906e2a99c319083bdf7cf16978f070e7fc03e52c41a618f415a8b5e0a68ae16
verify_fia 3 "$r/tw118-f1-r3.physical-5.bM0BRsRR" \
    5383d26b5fc765b6f1ba9c317f7c00bb547c6529e59e8c12e77d595bbc18281d \
    6dc6e058e48d074b494e06c12f1ef9c4b7ce1b3320824845092078d8f44d3935 \
    d454a92cbcec584e84d7c739282447e2b2a2192dc7307adc1a2a082c0c024c9e
echo "S118 evidence verified"

verify_tp 119 "$D/tw119-comm.N5ngy1MF" "$r/tw119-p1.msJg84vi" lane119 \
    e858bddae699b6a822ed73904101e13624ce2bacae89c0e511165dc4abc20a98 \
    89c72f0784c917d1f2f66aaedfe4107211f7133d4f37fd0d44f30bb3b3feff55 \
    ca9531037a5f2931ac8a7fbe9b49a1ff1b8fb96530566012d82deb2067aa993f \
    62bed8138b5b6a1b1b8cc2e98dc29b04bfd1424b17726daa2cbf38d0548e6f34 \
    2 "2370656 705927186"

cd "$D/tw120-screen.vR5XlNS0"
pin launch.sha256 c8284fddd8656c0021abfc2355ae6742b7ae59ccd28425a51308e570039c786a
sha256sum --quiet -c launch.sha256
for f in *.py;do cmp "$f" "$F/$f";done
pin report.json 12a2393abf3b4c3a50b90548c39c7f99efb2714ce7e6a460991bef17060aa7e3
python3 -B merge120.py "$D" | cmp - report.json
echo "S120 simulation verified"

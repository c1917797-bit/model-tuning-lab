#!/usr/bin/env bash
# Independent offline readback. No requests, scheduling or device initialization.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
F=$(realpath -e "$(dirname "$0")")
D=$(realpath -e "$1")
r=$(dirname "$D")
W="$D/tw38-oracle.PYEzbwtI"
J="$D/tw114-admit.oOsmSNvz"
X="$D/tw116-clock.mfg2R2Gq"
pin() { echo "$2  $1" | sha256sum --quiet -c -; }
pin "$X/launch.sha256" 58759d562a8d41dac5682c11d85e2515713da3f8815e79e04062e795182071ef
(cd "$X"; sha256sum --quiet -c launch.sha256)
pin "$J/launch.sha256" ce7a2f3c6887cb1b9676941da3d034200da6e87f436d411cf79630ca954753f2
cd "$J"
sha256sum --quiet -c launch.sha256
grep -qx 0 relay114/exit
for f in ready114.py entry114.py relay114.sh wire111.py;do cmp "$F/$f" "$f";done
cmp "$X/admit116.py" "$F/admit116.py"
cmp "$X/test_admit116.py" "$F/test_admit116.py"
export PYTHONPATH="$W:$D/tw19wd:$D/tw22paper:$F"
owners=()
arm() {
    local phase=$1 owner="$r/$2"
    pin "$owner/SHA256SUMS" "$3"
    pin "$owner/Aobs/READY114.json" "$4"
    pin "$phase.start" "$5"
    pin "$phase.evidence" "$6"
    pin "$phase.json" "$7"
    grep -qx 0 "$phase.exit"
    (cd "$owner";grep -qx 0 exit_code;sha256sum --quiet -c SHA256SUMS
     sha256sum --quiet -c "$J/$phase.evidence"
     find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | cmp - "$J/$phase.evidence")
    owners+=("$owner")
    python3 -B "$J/entry114.py" audit "$W" "${owners[@]}" | cmp - "$phase.json"
}
arm one tw114-n1.qTFqUG7Q f68b4b5f89279328ea9767eeda12ec27c24542f581035847a5b5d669405509bd \
    96233652d5d55be8bb2a8478da7fad7417a8be64538e7ab3ceb1151ffca5f002 \
    359b6b68c217483c11fca0106ae8d0ee69807541eb1a54cf8e5031caaf7fad21 \
    7ff5cb26751b2f0741fa4ea1728dad875d807e81baddd7abf3ff5eab14a3a0a9 \
    497e9cc89035e5100c1092ba3fa3dc5e7d8e40a7ef66a75d539919a3ecc02e17
arm two tw114-n2.xOa5g1zH b047227d876eda544647682a8313eefbb759dedf22fe1c9e691961701857cd83 \
    0345d949d1abfc8ac16001dd1ef20e338e55f5832d6d441c1b03b7c822c01201 \
    9bfb2e4fd3ba6dea5a3a2709703ec667321487cb1c69238e78d47ee6aebc218f \
    b1d02fcfab424ae6f0533725ed7c9ffc75fb1345ceb1c84f616904d460e3d1b9 \
    cfa725404d0f8ac0073f54e01c6e16e04adc75eb21dde60f1ad7d9ec652ecfd7
pin "$X/report.json" b6e7b1d7f911207225fc402aa9160edd9f5ec44427c785bad56a66a8868ad582
python3 -B - "$J" "${owners[@]}" < "$F/admit116.py" | cmp - "$X/report.json"
echo 'S114 native repetitions and S116 order, layout and reduction comparisons reproduced'

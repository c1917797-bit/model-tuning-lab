#!/usr/bin/env bash
# No inference. Re-read all wires, deployment, independent grading summaries and worker records.
set -euo pipefail
umask 077
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONDONTWRITEBYTECODE=1
F=$(dirname "$(realpath "$0")")
D=$(realpath "${1:?evidence root}")
r=$(dirname "$D")
N="$D/tw137-qual.bNjfRjKj"
Z="$D/tw137-graded.GZF9QuS7"
U="$D/tw137-check.Dp6fe6D0"
T="$D/tw138-down.lymjYaaJ"
R="$D/tw138-risk.DynL01cw"
pin() { echo "$2  $1" | sha256sum --quiet -c -; }
pin "$N/launch.sha256" 11cf3aebebb7caf91ba1e50236ba22edea133cdb6876eb642cbdf5cee6ecc2e1
pin "$Z/launch.sha256" b97c3edb7806e0ee064b35475b41a5a4e94270c65cd873ab28a87c13170b004e
pin "$Z/grade137.sh" e406e73779a326fe83300d07ee1bf5890837ffa6273feeedadd2a2d68f4d9854
pin "$U/launch.sha256" a73d18228f459db00a81599d752ef6d9e33cbe296c00d9c4a6f571f561340585
pin "$T/launch.sha256" e51657dc9e75ad51f22647ed10ad76aa28fd61df8f445148018861b00b2395f1
for d in "$U" "$Z" "$N" "$T";do (cd "$d";sha256sum --quiet -c launch.sha256);done
pin "$R/report.json" e55b1492a2433a7dacfacab2658ccdf4ae5079ef3187803a36e92ecc74d3be8b
cmp "$F/risk138.py" "$R/risk138.py"
cmp "$F/mixed137.py" "$U/mixed137.py"
for f in trial138.py trial138_owner.sh relay138.sh;do cmp "$F/$f" "$T/$f";done
python3 -B "$F/risk138.py" "$D" | cmp - "$R/report.json"
grep -qx 0 "$N/relay137/exit"
grep -qx 0 "$Z/grades/exit"
python3 -B "$N/quality137.py" plan "$D" | cmp - "$N/plan.json"
C="$D/tw137-case.6KYXuh9b"
pin "$C/launch.sha256" 0c7639325a3cc658c946c3de51cd482d034d365c5c7f8fb9b59873953788c85d
(cd "$C";sha256sum --quiet -c launch.sha256)
cmp "$F/split137.py" "$C/split137.py"
(cd "$N";sha256sum --quiet -c - <<'EOF'
d4130e28d51b9ab5dfdac69edb903cd34df5f996e965df57c278da06e4ecc8f5  A.json
37d1254c4880fa213f9cbb04fceed043cc62e1a005e3020499809e2f34dcb945  B.json
f721598d1e1ae9c29d20a7a552604c74fa20381d5ec320bd51d02ccf17303c50  tw137-q1a.tvDXT2KN.evidence
14105f46540f974d6e3ab7ceefae4bf94658ef6b6613c955edf650b4eeeeed56  tw137-q1b.Mb6Ws8DH.evidence
EOF
)
pin "$Z/grades/results.sha256" 59919795bda7f45c99735b5d0ebf7cfef101f9594e9ea0d17fb445d24d942914
(cd "$Z/grades";sha256sum --quiet -c results.sha256)
pin "$U/A.json" 04de3da03e5e356474492392eace011e9158409a8abf8fff2706826808ae7521
pin "$U/B.json" 11b0f337af865e2e9dd649c26537499ff1fb2ffb4075d87e7f185cff4d9d9fb9
pin "$C/split.json" 018a1c1c262ead75fe34ac70cdab2674147b9917c92da23b8cce894df45c3a18
for role in A B;do
    python3 -B "$F/mixed137.py" "$D" "$role" | cmp - "$U/$role.json"
done
python3 -B "$F/split137.py" "$D" | cmp - "$C/split.json"
/usr/bin/python3.11 -B "$Z/score137.py" wire "$D" | cmp - "$Z/grades/wire.json"
/usr/bin/python3.11 -B "$Z/score137.py" compare "$Z/grades/A.json" "$Z/grades/B.json" | cmp - "$Z/grades/compare.json"
echo S137-verified
O="$r/tw138-p1.gxDnlqrn"
pin "$O/SHA256SUMS" 9ae2077f0cbbe65edc59bbdb96772b25fd6174b99b2746a1d888b79b3709e61e
(cd "$O";sha256sum --quiet -c SHA256SUMS)
pin "$T/audit.json" f9d3d7fd84b2dde61de352c1847671e9eeeaab642208107e84d9d2c793c4ca0d
grep -qx 0 "$O/exit_code"
grep -qx 2 "$T/relay138/exit"
grep -qx 2 "$T/audit-exit"
bash "$T/trial138_owner.sh" plan "$D" | cmp - "$T/plan.json"
reject() {
    set +e
    "$@" | cmp - "$expected"
    local status=("${PIPESTATUS[@]}")
    set -e
    [[ "${status[*]}" == "2 0" ]]
}
expected="$T/audit.json"
reject bash "$T/trial138_owner.sh" audit "$D" 2174aedb13e1ba39a62352b9c97ac0790256fb9d04b629fd20d272f4f993772e "$O/results"
echo S138-rejection-verified
export Q38_TW_LIB="$D/tw35"
capture="$r/q38tw-frame03.RBT4Om1Z/candidate"
check_screen() {
    local num="$1" path="$2" owner="$3" launch="$4" run_hash="$5" inventory="$6" report="$7" code="$8"
    pin "$path/launch.sha256" "$launch"
    pin "$owner/SHA256SUMS" "$inventory"
    pin "$path/audit.json" "$report"
    grep -qx "$code" "$path/relay$num/exit"
    grep -qx "$code" "$path/audit-exit"
    grep -qx 0 "$owner/exit_code"
    (cd "$path";sha256sum --quiet -c launch.sha256)
    (cd "$owner";sha256sum --quiet -c SHA256SUMS)
    for f in "band$num.py" "band${num}_owner.sh" "relay$num.sh" range33.py range33_owner.sh; do
        cmp "$path/$f" "$F/$f"
    done
    python3 -B "$path/band$num.py" "$capture" | cmp - "$path/plan.json"
    set +e
    python3 -B "$path/band$num.py" "$capture" "$owner/results" --pin "$run_hash" | cmp - "$path/audit.json"
    local status=("${PIPESTATUS[@]}")
    set -e
    [[ "${status[*]}" == "$code 0" ]] || return 78
    echo "S$num-readback-code-$code"
}
check_screen 139 "$D/tw139-paired.VHVy5zCI" "$r/tw139-p1.uZPvrGiX" \
    e3123c34cce6027909a87163c84eff7f245910e2a16c933c6ec08a844eb74adf \
    ee90169a8fd0f9bfebae4123277c8e1b5335f8857042a884d191f3a7d2f8c7c4 \
    0481f76991933b7b704168daa52bf03f786e8ad581f0d7245e9f4ade978a2e4f \
    eb0ce0b69008decc475043b8be50255ccb5735fe0aac57dd533e1e3bcf45fb7f 2
check_screen 140 "$D/tw140-full.fBlOqvJC" "$r/tw140-p1.jZn78vcb" \
    c9f9d2c9c8102c5a13edd5520c93ff7a6a12e86675a937843bbb233a899814fe \
    5d8c5375b01c5c2a64c615f4317865688060ec5f7fd856555f6b6f836e7f89d3 \
    29e44f30cb6d8864d83f5a015cf9892e8114f8d570b08e3b293c5226356679d6 \
    df997467bd8f421b1a729b617d0a618d212746dd4a69369cb9346972c99433ee 2

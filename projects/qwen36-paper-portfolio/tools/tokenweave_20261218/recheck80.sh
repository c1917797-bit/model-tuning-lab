#!/usr/bin/env bash
# Read-only yyp recheck. No service, model, tensor extraction or device access.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
F=$(realpath -e "$(dirname "$0")")
D=$(realpath -e "${1:?pass the original evidence directory D}")
r=$(dirname "$D")
(
    cd "$D/tw78-geometry.exwLf521"
    echo "9c4c2e192bda57f52f5c7e4e2b964135e37921482fd8ce4ea3844f17009dd845  report.json" | sha256sum --quiet -c -
    cmp residual78.py "$F/residual78.py"
    PYTHONPATH="$F" python3 -B residual78.py "$D" | cmp - report.json
    echo "S78 matched both historical pairs"
)
va=/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/rootfs/vllm-workspace/vllm-ascend/vllm_ascend
J="$D/tw80-graph.XaqGHYpd";cd "$J"; export Q38_S62_ASCEND="$va"
U="$D/tw79-tail.xAj6GJFo";S="$D/tw60-state.9idZHFgG";N="$D/tw42-free.HZhvNSCt";P="$D/tw47-proof.a1Rl7FRR"
O="$r/tw79-fla.fXEk5QGu"
export PYTHONPATH="$U:$S:$N:$P:$D/tw19wd:$D/tw22paper"
sha256sum --quiet -c sources;
R="$D/tw80-repair.r1M1Uo4H"
echo "a3de897c802754e026fa49b2303d05f625d0403b95f64306fa6495b7998f18a6  launch.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
(cd "$U"
    echo "10903640b51f180198b97d1a272092f7dcf82f451857fe72f5aa09f9c14e73bd  launch.sha256" | sha256sum --quiet -c -
    sha256sum --quiet -c launch.sha256
    grep -qx 1 relay79/exit
    for f in observe79.py state79.py relay79.sh;do cmp "$f" "$F/$f";done
)
(cd "$O"
    grep -qx 0 exit_code
    echo "e7860609d267c24998523b7086c60ef8977638419ad3446a0c6b14d341195bee  SHA256SUMS"|sha256sum --quiet -c -
    sha256sum --quiet -c SHA256SUMS
    sha256sum --quiet -c "$U/evidence"
)
while read -r _ src;do cmp "$src" "$F/$src";done < sources
# Recreate the pinned S60 environment. -s still excludes the user site.
env -u PYTHONNOUSERSITE python3 -s -B recover79.py "$D"|cmp - parent.json
python3 -B read79.py "$O/Bobs"|cmp - profile.json
echo "S79 matched observed outputs, unequal states and original observer rejection"
grep -qx 1 relay80/exit
(cd "$R"
    echo "1c8de9d3cbbb9b24a7030e9a3cfae9028c2fcfd0c1eb1187c8e3b1d1f73b0de1  manifest"|sha256sum --quiet -c -
    sha256sum --quiet -c manifest
    cmp recover80.py "$F/recover80.py"
)
export PYTHONPATH="$J"
total=0
while read -r i owner manifest result audit; do
    [[ "$i" == "$total" && "$owner" == tw80-f1-r"$i".physical-"$((2+i))".* ]]
    v="$r/$owner"
    sha256sum --quiet -c - <<CHECK
$manifest  $v/SHA256SUMS
$result  $v/piece80.json
$audit  $R/check-$i.json
CHECK
    (cd "$v";sha256sum --quiet -c SHA256SUMS;grep -qx 0 exit_code)
    m=$(python3 -B -c "import json;print(json.load(open('parent.json'))['timing79'][$i]['event_sha256'])")
    python3 -B "$R/recover80.py" "$J" "$v" "$O/Bobs/private79-r$i" "$i" "$m" | cmp - "$R/check-$i.json"
    total=$((total+1))
done <<'ROWS'
0 tw80-f1-r0.physical-2.wtpBLdZ3 bfbbc079fff907ce33bfc59921b0ce30e8f7438ac26f33b4731bbfad890798cd e6ac9ead26856ad80c40fed29e8ddbb6b599c6eec3e1fcf3248e5e91b9ccbaa0 3066478b3da918356173e998125ee836bb069bd5dcca5d45b695cc392470f6df
1 tw80-f1-r1.physical-3.AKvopfoc 8ab07b4b5f2125cb890f6f8ced8ae9e7bbde81112d26714a5837aed09eefb750 dc8d324ec2926f8d49d7b830454cfd3512c4bb7404616db816fa350b7aac112a ee7e5c4061fa93f45ae1d53c9fb17fddb87f198faf49b0f095e51f8071e96f7d
2 tw80-f1-r2.physical-4.IxDbel7D eb3f12bad5b5bd9db39ee21d0b89e9798af80891d8e197e577829746271e3ea9 af200dbde0056858b36a7fb4ef930baf8b38713e27e2137c508711485150f918 847452ce3db792ad3d0011a26ad169655c49b3164166a7ca21477d1d981ec400
3 tw80-f1-r3.physical-5.IbTmE27p 0687dd3424032d091573f6220d2cefd4cda40e9903dee25c743fdea4a86814c8 622b3c97cb696032e534a42b291c94689421f916686071d9b9d81db6d9813dce 48b530b7181ae38ff8e97be911b00187aeab508e569ec3fe23935f817f018401
ROWS
[[ "$total" == 4 ]]
echo "S80 matched all closed owners, parser refusals and paired measurements"

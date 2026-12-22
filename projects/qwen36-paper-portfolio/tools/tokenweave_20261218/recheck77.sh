#!/usr/bin/env bash
# Read-only yyp recheck. No service, model, tensor extraction or device access.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
F=$(realpath -e "$(dirname "$0")")
D=$(realpath -e "${1:?pass the original evidence directory D}")
r=$(dirname "$D")
check_fia() (
    local n=$1 path=$2 pin=$3 rank owner manifest result audit
    cd "$D/$path"
    echo "$pin  launch.sha256" | sha256sum --quiet -c -
    sha256sum --quiet -c launch.sha256
    while read -r _ src; do cmp "$src" "$F/$src"; done < launch.sha256
    grep -qx 2 "relay$n/exit"
    local total=0
    while read -r rank owner manifest result audit; do
        [[ "$rank" == "$total" && "$owner" == tw"$n"-f1-r"$rank".physical-"$((2+rank))".* ]]
        local p="$r/$owner" verdict="relay$n/audit-$rank.json"
        sha256sum --quiet -c - <<CHECK
$manifest  $p/SHA256SUMS
$result  $p/fia$n.json
$audit  $verdict
CHECK
        (cd "$p"; sha256sum --quiet -c SHA256SUMS; grep -qx 2 exit_code)
        python3 -B "fia$n.py" --audit "$p/fia$n.json" | cmp - "$verdict"
        total=$((total+1))
    done
    [[ "$total" == 4 ]]
    echo "S$n: four closed owners, all four original numerical rejections reproduced"
)
check_fia 75 tw75-fia.lKVb3pqE 213d4224298293c7d327ff3fc8982acd15e9c05e03a741767dcfd84188de608c <<'ROWS'
0 tw75-f1-r0.physical-2.5ZoMS5uU 93ca4cce313481f4b128b6f53c2d2a2ba60ed296b26d26134079294b52c57312 229777aabfc93b7655936f0d22a7b2d7bbb61b0c1d1dccbfd628e8339b67edc1 c833082589cff93905f10ab06a2d38e3080f23f87b1c62e27aea22ff55d6801c
1 tw75-f1-r1.physical-3.1XOZHTiQ ffbaafd3fec1d531f83999668cd34062b94296e2d147de942e501106c65c6253 c4187d93ee0d37461b5ec004765a226a4cedd729f75b7e92694cc59978c8c557 3e32c7715f7b590364fc2a4185a09608b552c79db5c05238a435fbc7ba3f47f8
2 tw75-f1-r2.physical-4.U1bsc9UL b5d8ed5680404c832747d29680c5995443a33670b13db6ffbeb1662198e8ab7b 2acc4a4e7453784081d60d06831518aedf055975fea620e057ba06d8b322c8ed 925e52ce7c928c82fca472c1d1503157412cb30706ee700ea42e86dce12114b4
3 tw75-f1-r3.physical-5.LSYkOadY 79984d86ce3bf3cfa6dfea7eb6be712d70a15b0589a080112744accc56ded709 5d79d359a79bf7e0d4ca6282d6128972c5e70395da502342be05279f177440da 0a081c65e5ac54e45b2102bb04cf945c716166700d780bb05cf7f2065c207c07
ROWS
check_fia 77 tw77-fia.ogZ1GQvs e11217ff836973c16513d70947321f147a28ac935a2425c34bf98fcf5752a722 <<'ROWS'
0 tw77-f1-r0.physical-2.aZ5vKKdc 9cda6460df03cfbc6fd087766a911c7753cc7a0abc04f7ad9fdebdcf97d7aca5 d688a143bb791f238241f4b6d017b3dfd18c011bed0978bddfc760c49fbfd910 b907e6461dce365347ac17c0d8dabdcf356f971d692353f3b958d0df5057b3b6
1 tw77-f1-r1.physical-3.HXb2gH9I 4c9939f480c0ce43dd6cfb3ed723e21e080bcd25cc4b0a5eff8887cffa6d50f2 4209dbc8edbfa17350420b027c3d3cd81779122bb71b7fd14f53ecfef1756111 46ee275a75f4eee4fcf4020fdb54769dac799189d280e5c7805a02f6820add99
2 tw77-f1-r2.physical-4.Pf693gS2 d3c4b33fd9a9b4d9625755b26905b457a1f953e7f3b1bbcbfeba810d842bab41 303d1b6c0d93b0637b64b52b5976f6e6f2cf5dc063b861d5acbf9652b232527a ed60a0cfb732dbb75501bb50346a9f1ed4f2a2dbc37bd1c436cfccd6e6227d02
3 tw77-f1-r3.physical-5.8pseI20R 8a9a2bda2ed376c63abe569e7622200118a2fe1deb5470ebb040031f6a4c3e5e f7cfa17f403ec23887d5c8906081394f2cacc0610686af8a01ad74d191b6cf67 71c1d5f017bccbea59939ca9fe7852a8dc3ceea5eb6ca254b573bdfee26603e6
ROWS
(
    cd "$D/tw75-wire.QXndfTpt"
    sha256sum --quiet -c - <<'CHECK'
0948edc7690108f9ae26c1ebe03c09da9867a2377361fc8199c8f46087ae6bd6  launch.sha256
06075601ef330eb38ca5a1853febae9678814d4eff18d653e6027102bf17ae75  32768.json
7b28b65bb7dd02e7ca1969d3a7163aecb27342dc486d241bf6b08336b3c8fd0f  65536.json
CHECK
    sha256sum --quiet -c launch.sha256
    for f in ingress75.py wire41.py ingress41.py; do
        src=$(awk -v name="$f" '{n=split($2,p,"/");if(p[n]==name) print $2}' launch.sha256)
        cmp "$src" "$F/$f"
    done
    echo "S75: both loopback reports and sources verified"
)
(
    cd "$D/tw76-split.aLxYNWPd"
    sha256sum --quiet -c - <<'CHECK'
80d1e262b0d59412ef1a6dd92ef327ac99bcb9dc9a46274b02e17b2d1a728d50  split76.py
830ed328e6abbb0c4999c6bcacf4ff9c3f46b1f67e4cbdd70260f79a785d4d87  comm67.py
98d188f2132ee4a4be6a1794a78c453cc3cc3e55c8aac841e77052dca25fbeaf  report.json
CHECK
    for f in split76.py comm67.py; do cmp "$f" "$F/$f"; done
    python3 -B split76.py "$r/tw43-c1.NoiAPGH6" "$D/tw43-check.ZkyfGGwb/audit.json" | cmp - report.json
    echo "S76: same projection from four ranks, byte for byte"
)

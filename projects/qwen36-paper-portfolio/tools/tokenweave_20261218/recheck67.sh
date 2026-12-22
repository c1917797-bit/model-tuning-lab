#!/usr/bin/env bash
# S67 read-only. Original evidence host, no service entry.
set -euo pipefail
D=$(realpath -e "${1:?original evidence folder}")
r=$(dirname "$D")
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
K="$D/tw64-row.m7Tzym6M"
Z="$D/tw67-cross.NFP8Y4s0"
L="$D/tw67-strata.JZn2UNLa"
sha256sum --quiet -c - <<CHECK
497f166d5ebf46f94807d5394a881607705ae841b9859b47cec3d1d48f0cd3d0  $r/tw64-r1b.uFtvaxbh/SHA256SUMS
0c7c8f6475fb45e2aea194948f566f0f709cb1182f8968a8f7a08ddada68745f  $K/Bobs.json
e482c524bcbbade414846f9d6c0e5f0b545bb8699cd795105281dbde87f01deb  $K/Bobs.start
e63ddea5f10c6bba599219a5e006c0c28535d8af53e78243911b8e140d317585  $K/Bobs.evidence
13c38c6def614bcea36756d178952dcfa90d200994628beccbc322860495012a  $Z/launch.sha256
87e3a377452b5cf9203bb7cbfbdb11a217dd861323731b9df56fd34fcde1cef1  $Z/comm.json
c3d176c28e93645e7adc6dcb537c81dc5cfe5d9606f2b1c2654a3c7380c7fa25  $Z/report.json
cdb21131f33f70bc36495676539d0f4f37cc0601b164ad5bb7c3072d4f4da395  $L/strata67.py
335f86c6086d454a69b9ac9c5e2e61fd9233324f4e6505069dabdcb364915c46  $L/report.json
CHECK
grep -qx 2 "$K/relay64/exit"
grep -qx 0 "$L/report.exit"
grep -qx 0 "$Z/report.exit"
(cd "$Z";sha256sum --quiet -c launch.sha256)
# strata67 requires the original four-arm report to reproduce byte-for-byte.
PYTHONPATH="$Z" python3 -B "$L/strata67.py" "$D" | cmp - "$L/report.json"
env -u PYTHONPATH python3 -B "$Z/comm67.py" "$r/tw43-c1.NoiAPGH6" "$D/tw43-check.ZkyfGGwb/audit.json" | cmp - "$Z/comm.json"
echo "Verified S64 exit 2, four-arm histories, row partitions and S43 conditional timings."

J="$D/tw68-side.BbNlbB8M"
o="$r/tw68-s1.hzH1O1ES"
cd "$J"
sha256sum --quiet -c - <<CHECK
c25f53b63854608b0ad976a87c15eac70a712d0f0d52794c71cf4b6982cda7cb  launch.sha256
5b93433a7db5c30b45608fdd2a97e02e02d62a902796d1f2291689670d2873da  $o/SHA256SUMS
0fd3d25e37a85df1f971406283c01ed29699758b4ab0cb15bb213916da6b10a5  tw68-s1-audit.json
CHECK
sha256sum --quiet -c launch.sha256
cmp plan.json tw68-s1-plan.json
grep -qx 0 "$o/exit_code"
grep -qx 2 relay68/exit
grep -qx 2 tw68-s1-exit
test ! -e tw68-h1-audit.json
(cd "$o";sha256sum --quiet -c SHA256SUMS)
pin=e251717774039bc9ee32f7b0eb1e3ecdc41c85859e8d48a7d4e7b1e75d602125
set +e
bash side68_owner.sh audit "$D" "$pin" "$o/results" | cmp - tw68-s1-audit.json
code=("${PIPESTATUS[@]}")
set -e
[[ "${code[*]}" == "2 0" ]]
echo "Verified S68 rejection on all four frames. No model timing credit."

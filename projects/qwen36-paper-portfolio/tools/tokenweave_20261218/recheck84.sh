#!/usr/bin/env bash
# Read-only yyp recheck. No service, model, tensor extraction or device access.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
F=$(realpath -e "$(dirname "$0")")
D=$(realpath -e "${1:?pass the original evidence directory D}")
r=$(dirname "$D")
main_receipt(){
    echo "$2  $1/SHA256SUMS" |sha256sum --quiet -c -
    (cd "$1";sha256sum --quiet -c SHA256SUMS;grep -qx "$3" exit_code)
}
cd "$D/tw82-head.zhRYkmKS"
echo "819ec60ae06e2c2ac9a5cc60b0e99c08a45e4445d495a3bccd0714598a72a6c4  launch.sha256" |sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
for f in *.py *.sh;do cmp "$f" "$F/$f";done
grep -qx 1 relay82/exit
Q="$D/tw82-review.uljMSHOS"
echo "8df43badc75fa299d541cbd71fffbd917415b3f8386059f80d7220242030374e  $Q/manifest"|sha256sum --quiet -c -
(cd "$Q";sha256sum --quiet -c manifest;cmp recover82.py "$F/recover82.py";cmp fia82.py "$OLDPWD/fia82.py")
while read -r i name owner report audit;do
    p="$r/$name"
    main_receipt "$p" "$owner" 2
    echo "$report  $p/fia82.json"|sha256sum --quiet -c -
    grep -Fq 'ValueError: trial' "relay82/log-$i"
    a="$Q/check-$i.json"
    python3 -B "$Q/recover82.py" --sha256 "$report" --rank "$i" --exit-code 2 --audit "$p/fia82.json" | cmp - "$a"
    echo "$audit  $a"|sha256sum --quiet -c -
done <<ROWS
0 tw82-h1-r0.physical-2.1dbhk8OY e5bdae061cacc1c7bb13bdf1cc9c0fb4a138c7edaf896a9d2da46b5a5b891f2c 07ae8454830c60e302f65bcb017d3d7ad1697de05365f605c267b4f6cfce059c 6b43bb1c5d30ab277918c6b7481496220f6a48eef3b323d2bcabe4b194ca0761
1 tw82-h1-r1.physical-3.mwbWmU0K 6d92b54e96cbb814d0d49258cb8ff6d70621353ba64e2bbe23a084390e558671 ef603c291f5e4f10c3e68b9bf64662c34c87a18df33792409b79a60d32a2fb4f 43c6212bab69e927e91e28ceb093cb8936f59a4ea6c346c6dc8ceab170284e91
2 tw82-h1-r2.physical-4.3lI9W3mB 18316deb5c1b07026af46fc8c8ee6b312f6e3e6c7585885499de7b5202bb5ac7 31efb0f34f5b965554165ed715c64a492fa509a42db7f27bec295c74a5b1d8a6 191136002818da800442bc1ceb0b1523278ff01e14b52bff709c525e4b655268
3 tw82-h1-r3.physical-5.CRrYinxk e7fbbffca69e098914b6a0f85cc360f7d047c0d42d990165d38f44e3157eff81 cb112e2cedfaefba0159de484a2026a801b4a322615773c25bb7342ac2172d5d 01548d16733089a937b6f196ee027e4bf8c31e651e46c30d59a3cc22296e11f7
ROWS
echo "S82 verified all 4 rejected ranks"
cd "$D/tw84-fold.gzhRhw5S"
echo "4baae0165e2013c3f72281af095996d68b27743d130cf8de6b7efc25960c6b55  launch.sha256" |sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
for f in *.py *.sh;do cmp "$f" "$F/$f";done
grep -qx 2 relay84/exit
python3 -B fia84.py --inspect |cmp - inspect.json
while read -r i name owner report audit;do
    p="$r/$name"
    main_receipt "$p" "$owner" 2
    echo "$report  $p/fia84.json"|sha256sum --quiet -c -
    a="relay84/audit-$i.json"
    python3 -B fia84.py --audit "$p/fia84.json" |cmp - "$a"
    echo "$audit  $a"|sha256sum --quiet -c -
done <<ROWS
0 tw84-h1-r0.physical-2.CFEVUYuW a9d9f8b1e8690334c47fba7d4e2f42e05f1e46610e0a210da1a6778269761d1e cf51a154e72e4ccac8396af8157c7005c3108d1c81e3122e2201c5e6d7eddea6 bb9f8e6b3e0f6b3024642045714bcf6fa07d8485087c4f8b5ea22d3f023f2be4
1 tw84-h1-r1.physical-3.Kfw5zUTv 80b1527f1f1779ca19d0be2037b631cde90e63a16fe1a1934ef5dda094857162 8770219874b08299f1206933dd03de597e32c99308bf5ce30ba1ae895cf496e2 978c382582e2a0db785685b435532a86e15fd78e1857eb516e3080cc6cd6a92b
2 tw84-h1-r2.physical-4.ngnSYhRi ad3759fef70d04bc79cb869b374bf97e147e76525f14c177dbe3852f5b7e65aa c4765fea4101243674a48b83f89e9138f9dfd5537854f0a131315ce91bbd0216 0a43991413ff83d483a5760e25d2dcf44ffe553632080841af7bf653757b1ba7
3 tw84-h1-r3.physical-5.5WoaiUWW 1765870a861044773504d225ed0676183a0f24a7ba271c90b491a08405537654 41b914d14244945aeeca76a75077810f7b0f497acb265729a66ce511c6776c25 33a7ac37515e95b387f30fe79972fe6c9d50e3382c9cab8939dcaa3e93667a1b
ROWS
echo "S84 verified all 4 rejected ranks"
C="$D/tw83-pair.n693IhnF"
J="$D/tw83-crc.lJQkb3b0"
P="$r/tw83-cal1.physical-2.onC8P4Ni"
O="$r/tw83-crc1.physical-2.Iy9xhFJI"
main_receipt "$P" 4257c722464f65447e1f78b1943b80b210b48a320aeebfdce316af1cea8c6412 0
main_receipt "$O" 4f8bcef901dae2f58ce6bf9bf891129bf992a566ab54b2f88f4cd604d96a33ab 2
cd "$J"
sha256sum --quiet -c - <<CHECK
7cb3520e56fb8d69fd0a3493e5eeea4434647cb97e7aa0437b5fadff75841078  $C/launch.sha256
7f4c07eafedb704c5f55093347c85fefda5a7b8912e1725f5a71ed8ba655899f  launch.sha256
7c47ce695d1b9b64002ad4fb05cd37a4ea78bee2d39823164572dd17d6766bfc  crc.sha256
b989f8140533d583318eea54bc4576f153c8463f79e730657d94499ca8cfa0a0  crc83/xy-summary.json
dd22954da04e8431f09be9e90ff9206cc40add6fedf9b081b60cda2eacff2549  crc83/optimization-result.json
289acc0349d0612af3de175df6694a7dbbf5fbb2801ad0b00237d78639a57954  crc83/xy-inputs.json
284ed2b924eaf4b30387d8fabd12424dd51574d5465626cb4ea71c0bc4905762  $P/stdout.log
aa34ae022c8ebd0f41c3694e23738a090ee3c065780621e29476b9ec4457863e  crc83/commands/fed4262f3c604b11a479e90b858a78f7/stdout.log
94fe7431138cd894e0c43a740c9105f98786091c6fd40c5945a8f723bdb49f23  crc83/commands/2fea399496964bedbb7127ad0f81ae8b/stdout.log
999d87b069d278418a3f2b0f756c3bfd2ee2318d70e00e87c9aa79a1d0f7b11d  crc83/commands/4c257849a22846d09e7c322064201dee/stdout.log
59b93eb3cfcdcd8a95723b6db3cdfbeac0cef2a298c4c2bfc09d83eca5e8ad07  crc83/commands/c62565f9f17e4d3d91815860a0e30c22/stdout.log
CHECK
(cd "$C";sha256sum --quiet -c launch.sha256;cmp campaign.json "$P/campaign.json";grep -qx 0 relay-cal/exit)
for list in launch.sha256 crc.sha256 external.sha256;do sha256sum --quiet -c "$list";done
for f in *.sh *.py;do cmp "$f" "$F/$f";done
grep -qx 2 relay-crc/exit
python3 -B - "$C" "$P" <<'PY'
from hashlib import sha256
from pathlib import Path
import json
from statistics import median
import sys
import evaluate83 as e
import prepare83
c,p=map(Path,sys.argv[1:])
root=Path("crc83")
def read(path):
    return json.loads(path.read_bytes())
def check(ok):
    if not ok:
        raise ValueError("S83 receipt mismatch")
before=read(c/"campaign.json")
after=read(Path("campaign.json"))
check(before["adapter"]==str(c/"evaluate83.py") and after["adapter"]==str(Path.cwd()/"evaluate83.py"))
check(dict(before,adapter=after["adapter"])==after)
inputs=read(root/"xy-inputs.json")
check(inputs==read(Path("precheck.json")))
for f,h in inputs["files"].items():
    check(sha256(Path(f).read_bytes()).hexdigest()==h)
s=read(root/"xy-summary.json")
pub=root/"optimization-result.json"
check(sha256(pub.read_bytes()).hexdigest()==s["verified_publication"] and read(pub)==s["result"])
check(s["mode"]=="local_fixed_list" and s["external_agent"] is False
      and s["requested"]==s["submitted"]==3 and s["winner_is_baseline"] is True)
check([x["state"] for x in s["candidates"]]==["succeeded"]+["failed"]*3)
check(s["result"]["candidate"]==s["candidates"][0]["id"])
variants=read(Path("variants.json"))
src=dict(prepare83.variants(Path("coda83.py").read_text()))
src["native"]=Path("native83.py").read_text()
check(variants=={k:sha256(t.encode()).hexdigest() for k,t in src.items()})
logs={"cal":"tw83-cal1.physical-2.onC8P4Ni","m64mul":"fed4262f3c604b11a479e90b858a78f7","m64div":"2fea399496964bedbb7127ad0f81ae8b","native":"4c257849a22846d09e7c322064201dee","m128div":"c62565f9f17e4d3d91815860a0e30c22"}
for k,log in logs.items():
    f=(p if k=="cal" else root/"commands"/log)/"stdout.log"
    rows=[json.loads(line[7:]) for line in f.read_text().splitlines() if line.startswith("CODA83 ")]
    check(len(rows)==4)
    for row,case,values in zip(rows,after["cases"],e.CASES):
        good=k in ("native","cal")
        check(row["physical"]==2 and row["source"]==variants["native" if good else k]
              and row["nz"]==good and row["mode"]==("calibrate" if k=="cal" else "evaluate"))
        check(row["id"]==case["case_id"] and row["pre_mismatch"]==0 and row["passed"]==good
              and row["witness_mismatch"]==row["output_mismatch"] and (row["output_mismatch"]==0)==good)
        if k=="cal":
            check(case==e.case(*values,median(row["device_us"])))
    print("S83",k,[round(median(r["device_us"]),3) for r in rows],[r["output_mismatch"] for r in rows])
PY
echo "S83 verified baseline and all three rejections"
cd "$D/tw85-rows.LXAN320w"
sha256sum --quiet -c - <<CHECK
515e8a1954aac1af303fafa41d2e155ae124e4b0267a1c41e69be60d9766be0b  rows85.py
830ed328e6abbb0c4999c6bcacf4ff9c3f46b1f67e4cbdd70260f79a785d4d87  comm67.py
699b44d0add8e0139c82e0692fd4e00f96d531eb1827627da5f96be3a4b47809  report.json
CHECK
cmp rows85.py "$F/rows85.py"
cmp comm67.py "$F/comm67.py"
python3 -B rows85.py "$D" |cmp - report.json
echo "S85 no identical MLP input rows within any of four Q32 frames"

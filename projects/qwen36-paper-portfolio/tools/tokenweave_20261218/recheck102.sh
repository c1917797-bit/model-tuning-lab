#!/usr/bin/env bash
# Replay the diagnostic audits only. No MAIN registration or model service.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
F=$(realpath -e "$(dirname "$0")")
D=$(realpath -e "$1")
r=$(dirname "$D")
pin() { echo "$2  $1" | sha256sum --quiet -c -; }
owner() {
    pin "$1/SHA256SUMS" "$2"
    (cd "$1"; sha256sum --quiet -c SHA256SUMS; grep -qx 0 exit_code)
}
stage() {
    local j="$D/$1" n="$2" launch="$3" audit="$4"
    shift 4
    pin "$j/launch.sha256" "$launch"
    pin "$j/audit.json" "$audit"
    (cd "$j"; sha256sum --quiet -c launch.sha256; grep -qx 2 audit-exit; grep -qx 2 "relay$n/exit")
    for f in "$@" "relay$n.sh"; do cmp "$j/$f" "$F/$f"; done
}
report() {
    local path="$D/$1/report.json"
    pin "$path" "$2"
    shift 2
    "$@" | cmp - "$path"
}
verify() {
    pin "$D/$1/launch.sha256" "$2"
    (cd "$D/$1"; sha256sum --quiet -c launch.sha256)
}
rejected() {
    local output=$1
    shift
    set +e
    "$@" | cmp - "$output"
    local code=("${PIPESTATUS[@]}")
    set -e
    [[ "${code[*]}" == "2 0" ]]
}
verify tw103-verify.NdRYl0dE 810c2f5cd06c96c94bf36beebb44e4fabb32c7746b9ede8dc8a7d70683b3163b
report tw103-verify.NdRYl0dE ec8099c2816d7db126b01c0e50ce4fc37e9dbcd6b92f6dee1cd045c9a739fa41 \
    python3 -B "$F/admission103.py" "$D"
verify tw106-trees.kRkd1HQ2 1c3741365f069639544f95eb97bb305ee0ba3f73e24508389b5a1b4923a6768a
report tw106-trees.kRkd1HQ2 02ffb968615124786a3371cff70fc78fbe2bcae24bf6d9a59f76895012b20139 \
    python3 -B "$F/tree106.py" "$D"
verify tw107-wire.wroytByN 5ebc9a9d540e23cdfff83fb478e5a506e325bce77d4ee2f0c1e9c3060bdac0a2
pin "$D/tw107-wire.wroytByN/report.json" 117904791e36762f88e830b8664b5b6673de71d4777b70f30fb1d00acb099988
cmp "$F/wire107.py" "$D/tw107-wire.wroytByN/wire107.py"
echo 'S103 and S106 reproduced. S107 archived transport sample verified, no new sockets.'
verify tw104-ffn.j4BVV0lZ 11816ad20a3f4114600b31cd2a1d40639faf55e9288ab65ba4dcd9a69cd76a0e
j="$D/tw104-ffn.j4BVV0lZ"
for f in stripe104.py stripe104_owner.sh relay104.sh test_stripe104.py; do cmp "$j/$f" "$F/$f"; done
files=()
owner "$r/tw104-s3r0.physical-2.r0rAyuyD" 1e63ce23bd94520addc78fd616b4386ab065f7fb6e378fdfadf622d7cc797f7a
files+=("$r/tw104-s3r0.physical-2.r0rAyuyD/stripe104.json")
owner "$r/tw104-s3r1.physical-3.z8J1ufh1" b1bbca082edaba7b483c65a69fd214383db1d85c6e10a3907acd3b05dcbc0133
files+=("$r/tw104-s3r1.physical-3.z8J1ufh1/stripe104.json")
owner "$r/tw104-s3r2.physical-4.4j0oNls1" daad9c64c0f4a24db7608a8a0d9e9608fdcc687a9d5fff2e4a3062edc753a110
files+=("$r/tw104-s3r2.physical-4.4j0oNls1/stripe104.json")
owner "$r/tw104-s3r3.physical-5.vEl19Zu8" 32a4999e9ee989f11cc4aee9290be6e18ca11838dfabe5031d6084f13499aa5a
files+=("$r/tw104-s3r3.physical-5.vEl19Zu8/stripe104.json")
pin "$j/joint.json" 99828e641dbdd8979794dac78bf864aa24b0c946a2e43dfad168de42aff8f383
grep -qx 2 "$j/joint.exit"
rejected "$j/joint.json" python3 -B "$F/stripe104.py" audit "${files[@]}"
echo 'S104 stripe screen reproduced'
stage tw102-slots.FzUJj7zY 102 \
    07d730657fbe8fd955bf69653416b401b18fbee416ef4114967855dd24496cf5 \
    ce2ff48a44367742210b842944d2520b6c73d902dba42e79487a058d7adc7162 \
    state97.py observe97.py tap69.py state102.py slots102.py
owner "$r/tw102-slots.IJVWyDmi" 01d71e41943caf61f1efa15cbc7251fdc16dc3dd199bf9e321ff39f9a7cf6d80
verify tw102-read.H0SdxVqT da8345a6f74f7d8d77e235744fb53a0d08687ccbd4ac9316d19598bf5da85ec6
cmp "$F/read102.py" "$D/tw102-read.H0SdxVqT/read102.py"
report tw102-read.H0SdxVqT 3de047d12fc4cb46930fbe0726c964ef0f48710bda6dde2e88c0342b074aac3e \
    python3 -B "$F/read102.py" "$D/tw102-slots.FzUJj7zY"
echo 'S102 live input continuity reproduced'
j="$D/tw105-private.lL5S4e3I"
verify tw105-private.lL5S4e3I 919ded13826d680a58c18b153cc5f160a92725e4f6ec8960260bc7387b585f67
for f in replay105.py replay105_owner.sh relay105.sh test_replay105.py; do cmp "$j/$f" "$F/$f"; done
py=/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/exact-image-python
pin "$py" a1f436205241e6d71d23e76f2cde8f2054abe30aab55ff7c7db07a1f98336773
review() {
    local o="$r/$1" a="$j/relay-$2" card="$3"
    owner "$o" "$4"
    pin "$o/replay105.json" "$5"
    pin "$a/audit.json" "$6"
    grep -qx 0 "$a/exit"
    (cd "$j"
        export PYTHONNOUSERSITE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
        "$py" -B replay105.py audit "$card" "$r/tw102-slots.IJVWyDmi" 576 0 "$7" \
            --report "$o/replay105.json" | cmp - "$a/audit.json")
}
review tw105-p0s576l0.physical-2.hdQJRiDe tw105-p0s576l0 2 \
    bea2eb980b93579d2005d5ede6f7742c111c40cf0d2479b3e2308409243b5305 \
    215795fca8c7579997af3f0262089d24a2bf5245af3ef9e9d9c81d1aceb0ea4a \
    e930b63ba190ffde920507e49f3b057eca605ec57b0353d66a4dc60d941ed8ee \
    c35633b06a06f98b0fadfdb14decaee0a2005bd1cfcc876736e196dc73dbc450
review tw105-p1s576l0.physical-3.Sng7RCZ5 tw105-p1s576l0 3 \
    1b11e2fcd46759ceaa4e8cc5f63e17544db1296a06240a1f5d35d260644994bc \
    5ee5197bf8ccf0e20ef7ee7b319587b467449aaa154289de6a9226587aa96cd9 \
    03e141ac70be307e51e8d1ebc6edbeb815a09e39704a2d9a3f7608a2af3fb1ba \
    3c0d9531e819bfa4d6b322de11ef50d1ec14ea61a4a98e663600ee6f3f7c4c56
review tw105-p2s576l0.physical-4.tjabfxdE tw105-p2s576l0 4 \
    8b20c3ad083172348c811778df47108ee93e523e8c7e7b76b0c79ed831d8cd40 \
    a0a707051db97067eac1be9c94ae63c884706f983a0446e04e9cc2b0b3b42831 \
    81a26bc13e72fd095bf0913228694f7dcf4c8e6db91fa652db3ebf1c67a1534c \
    9c69740da42615b47aa01bcd550cd97f41e46829a777200a4402385fa3c53bc7
review tw105-p3s576l0.physical-5.6HcKnt9k tw105-p3s576l0 5 \
    d2c27060e83764dc6d41bb4a0c72277167b00e0bf4f3a12ca6780eafc0959fd8 \
    347c34b33a1159c2af1d3d5ef3b17645f0b27f3725badbb1a01570836cab73f5 \
    97748104d70a9cb878f30f160d468127d89395d9b51a2322d6f4e118d0c05043 \
    2e6870c81776c8aa437c124b3cacbae251dfefa258c8056156587cfee9b7058d
echo 'S105 original and intervened calls audited without device replay'
verify tw108-check.LwKPn7pI 2791501c6d519aa2bf276e90690ca9a7bbbaf9e5a6255baa138296c2c5e963ba
report tw108-check.LwKPn7pI 6c52149cd8214582979b929a07f16953eb1a49c9f32fa7d0f5478658ff80eed3 \
    env -u PYTHONPATH -u PYTHONNOUSERSITE ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -s -B "$F/cross108.py" "$D"
echo 'S108 eight-run comparison reproduced'

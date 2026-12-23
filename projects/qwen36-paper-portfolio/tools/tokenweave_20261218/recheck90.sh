#!/usr/bin/env bash
# S90-S94. Closed receipts, CPU audit only. No new MAIN admission.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
F=$(realpath -e "$(dirname "$0")")
D=$(realpath -e "${1:?original evidence folder}")
r=$(dirname "$D")
verify_owner(){
    echo "$2  $1/SHA256SUMS"|sha256sum --quiet -c -
    (cd "$1";sha256sum --quiet -c SHA256SUMS;grep -qx "$3" exit_code)
}
chain(){
    local stage=$1 dir=$2 owner=$3 tag=$4 mode=$5 launch=$6 pin=$7 receipt=$8 audit=$9
    local entry="${tag}_owner.sh"
    (
        cd "$D/$dir"
        echo "$launch  launch.sha256"|sha256sum --quiet -c -
        sha256sum --quiet -c launch.sha256
        for f in "$tag.py" "$entry" "relay$stage.sh";do cmp "$f" "$F/$f";done
        echo "$audit  audit.json"|sha256sum --quiet -c -
        grep -qx 2 "relay$stage/exit";grep -qx 2 audit-exit
        verify_owner "$r/$owner" "$receipt" 0
        export Q38_AG92_MODE=$mode
        bash "$entry" plan "$D" | cmp - plan.json
        set +e
        bash "$entry" audit "$D" "$pin" "$r/$owner/results"|cmp - audit.json
        rc=("${PIPESTATUS[@]}")
        set -e
        [[ "${rc[*]}" == "2 0" ]]
        echo "S$stage exact audit match, original screen rejected"
    )
}
chain 90 tw90-nz.2mceSBQq tw90-p1.MfmW2ceI axis90 aiv \
    c0284ab1d4c42e8b06090afa03a53322ec1fb75b12b8153d69d437f47e705462 \
    77c9ca2a6f04957b420c02e544ef4478c52f9ab75be6e513338bb598bfb97577 \
    50f421ae4a8a1e96f4b3865450d571551777c5f4bb6a328387e040a05d3b5ba9 \
    d06e9367beadde1c5d798c0e13648e794db08146baef08f6e2bf48de43a1cc60
chain 92 tw92-aiv.HGLWt9ZZ tw92-p1.6vhub6RB flux92 aiv \
    9acbdef3c0a093c1142199148b68efe4d317c09d3519ecb9091ce2b96bfbc92e \
    8c6e9c28adbb880126f2869ff1af549a02117f91fde9d327bbb833049d572c5e \
    86e3fd46b777bcaf137157a9359a0e0c65912b41dc673ab6cc6e623cf94371ce \
    8e3eb0ebfcc1f895a9a0c89992245d60452e4b3c7ce37a191625bfae66b229ad
chain 93 tw93-ai_cpu.q58X9UDM tw93-p1.a6RXovWQ flux92 ai_cpu \
    15a5c6b23f4078f41ba38fe5770269175b11b4893eabc7966e66184b1cfb8a36 \
    1972668a550fae6b8eff8dcd8e51387c132b52a54e059cf7ab4df97ff9144b70 \
    bae516c66f8882251452a14780718742aa25566f93ec4f7e1e163d762b24ca82 \
    40fda038ac69aa1f3f360c2f2d0f403b290b675376d4d7e462dfb74ad042f0f0
(
    cd "$D/tw91-check.8aUWVrMl"
    cmp cross91.py "$F/cross91.py"
    sha256sum --quiet -c - <<'HASH'
83ecc6e63186d4279b43ff89be96e9cbf3e1537268b60d215af4dd7098ee2398  cross91.py
d518aeb52509e3cd871c77a42be4f05609f2a3bf45aad0f868538faf93a338f2  report.json
HASH
    grep -qx '0' report.exit
    env -u PYTHONPATH -u PYTHONNOUSERSITE ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -s -B cross91.py "$D" |cmp - report.json
    echo "S91 reproduced five complete arms, ten pairs"
)
(
    cd "$D/tw94-fla.KngnfvG1"
    echo "790b9fc97f32a226885a999cc3b78276e025adb726057ef45d43811ba5cc6bec  launch.sha256"|sha256sum --quiet -c -
    sha256sum --quiet -c launch.sha256
    for f in *.py *.sh;do cmp "$f" "$F/$f";done
    grep -qx 1 relay94/exit
    grep -Fxq '2344948 704819545' relay94/identity
    verify_owner "$r/tw94-f1-r0.physical-2.whobApdG" b88560b8ed277d7bae68b0648feffcede377863de6b5e2e568c7d26ce8f25ebd 1
    grep -Fq 'aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize failed: 161002' "$r/tw94-f1-r0.physical-2.whobApdG/stderr.log"
    verify_owner "$r/tw94-f1-r1.physical-3.dTu0z0Lj" 1945804c57a4b22ae2eb40b495424456f2933f5b7b91090511ea2bd17d2dbe6d 1
    grep -Fq 'aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize failed: 161002' "$r/tw94-f1-r1.physical-3.dTu0z0Lj/stderr.log"
    verify_owner "$r/tw94-f1-r2.physical-4.CBOJZ16F" 2ca4e18281b26baa7f12f0a2f7c721587b4684dfc6282ed3103a7cf5e0e28221 1
    grep -Fq 'aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize failed: 161002' "$r/tw94-f1-r2.physical-4.CBOJZ16F/stderr.log"
    verify_owner "$r/tw94-f1-r3.physical-5.N3RbQQdK" b6b577c6c1480c82967945642fa421665ab94f5fe593ceed57e114321e242fb7 1
    grep -Fq 'aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize failed: 161002' "$r/tw94-f1-r3.physical-5.N3RbQQdK/stderr.log"
    echo "S94 verified 4 workspace query failures"
)
(
    cd "$D/tw95-diag.9JznB2zd"
    echo "c11569bd14919ae792a2b276b4d60bc6f41e24471904005eb15f4c3c3901ef82  launch.sha256"|sha256sum --quiet -c -
    sha256sum --quiet -c launch.sha256
    for f in *.py *.sh;do cmp "$f" "$F/$f";done
    grep -qx 1 relay95/exit
    grep -Fxq '2346067 704874125' relay95/identity
    verify_owner "$r/tw95-diag.physical-2.ADEwgJsj" 63beef601bc722b67a15f6fc2879cfc39701b5e8698b6a0f5c10a065534619ab 1
    grep -Fq 'aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize failed: 161002' "$r/tw95-diag.physical-2.ADEwgJsj/stderr.log"
    echo "S95 verified 1 workspace query failures"
)
(
    cd "$D/tw96-detail.Z95kCSav"
    echo "c5f71c034641cc6097ba72b3dc25feb486f582ddb773e6f13b758a3dfd46d76d  launch.sha256"|sha256sum --quiet -c -
    sha256sum --quiet -c launch.sha256
    for f in *.py *.sh;do cmp "$f" "$F/$f";done
    grep -qx 1 relay96/exit
    grep -Fxq '2346445 704916912' relay96/identity
    o="$r/tw96-detail.physical-2.UTKg05oK"
    verify_owner "$o" 8666003e93e594b3c1cb3f13cf8303114fb6cc87f45caf4bdeefeff187ac4a82 1
    grep -Fq 'aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize failed: 161002' "$o/stderr.log"
    echo "0bdf0f67fb56725d7e62cbcda71c335a22b90a376db7b6889aa31341c508afbe  $o/recent-error.txt"|sha256sum --quiet -c -
    grep -Fq 'The prepare path is supported on Ascend950 only.' "$o/recent-error.txt"
    echo "S96 matched same-thread ACL detail for mixed QK normalization"
)

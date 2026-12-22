#!/usr/bin/env bash
# Verify existing stage evidence only. Never starts a serve or an NPU job.
set -euo pipefail
export D=$(realpath "${D:?directory holding tw19wd}")
r=$(dirname "$D")
cd "$D/tw19wd"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
for phase in "${@:?stage required}";do
    cd "$D/tw19wd"
    case "$phase" in
      range33)
        cd "$D/tw32chain.T1Lr09qH"
        export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
        export Q38_TILE28=Z Q38_BA_FMT=2
        C="$r/q38tw-frame03.RBT4Om1Z/candidate"
        pin=4f3151f07fad0549a680e87158fddcfb9ac768fef47f80f4ec5103a4f1ee3ae0
        entry=range33.py ;;
      chain32|held33)
        cd "$D/tw32chain.T1Lr09qH"
        export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
        export Q38_TILE28=Z Q38_BA_FMT=2
        C="$r/q38tw-frame03.RBT4Om1Z/candidate"
        pin=d9152f8e654fd128686ba094308e78610ff2ca62db219e6c2046a2fbe069f4ad
        screen=()
        if [[ $phase = held33 ]];then
            C="$r/tw28-capture.DAkiLSgt/candidate"
            pin=44dee92a8ca287ec7b95958b9c928509a566875112b11947d4a4a7c313f4e81d
            screen=(--screen "$r/tw29-chain32.vbYBzxLm/results")
        fi
        entry=chain32.py ;;
      npass)
        cd "$D/tw29pass.edrhzi4V"
        export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
        export Q38_TILE28=Z Q38_BA_FMT=2
        C="$r/q38tw-frame03.RBT4Om1Z/candidate"
        pin=ef8203ba2bc3e65ba884b292a9f8d8cb81d0a97aeb55d2eec424dcd85e0d6d9a
        entry=npass29.py ;;
      bound30|bound30b) entry=bounded30.py; side=P ;;
      abba30|abba30b) entry=interleave30.py; side=P ;;
      fixedc31) entry=fixed31.py; side=C ;;
      capturec31) entry=capture31.py; side=C ;;
      capturea31) entry=capture31.py; side=A ;;
      phasec31|phasec31b) entry=phase31.py; side=C ;;
      spana32) entry=span32.py; side=A ;;
      spanc32) entry=span32.py; side=C ;;
      cyclec32) entry=cycle32.py; side=C ;;
      pinc31|pinc31b) entry=pin31.py; side=C ;;
      streamc31) entry=stream31.py; side=C ;;
      streama31) entry=stream31.py; side=A ;;
      batcha31) entry=batch31.py; side=A ;;
      batchp31) entry=batch31.py; side=P ;;
      guardc30|repeatc30) entry=guarded30.py; side=C ;;
      alla30) entry=allranks30.py; side=A ;;
      allp30) entry=allranks30.py; side=P ;;
      fulla30) entry=fullpages30.py; side=A ;;
      fullp30) entry=fullpages30.py; side=P ;;
      livea30) entry=livepages30.py; side=A ;;
      livep30) entry=livepages30.py; side=P ;;
      stridea) entry=stride29.py; side=A ;;
      stridep|stridep2) entry=stride29.py; side=P ;;
      kvnative) entry=pages29.py; side=A ;;
      kvpack) entry=pages29.py; side=P ;;
      pack) entry=split29.py; side=P ;;
      combo|rollback30) entry=split29.py; side=C ;;
      both) entry=split29.py; side=Z ;;
      nativefocus) entry=focus29.py; side=A ;;
      packfocus) entry=focus29.py; side=P ;;
      combofocus) entry=focus29.py; side=C ;;
      bothfocus) entry=focus29.py; side=Z ;;
      clear|confirm) entry=clear29.py; side=Z ;;
      private) entry=isolate29.py; side=Z ;;
      privatep) entry=isolate29.py; side=P ;;
      gatecheck) entry=gatecheck29.py; side=P ;;
      overlap) entry=overlap29.py; side=Z ;;
      *) echo "Unknown stage" >&2;exit 1 ;;
    esac
    tag=tw29-$phase
    stages=("$r"/"$tag".*)
    [[ ${#stages[@]} == 1 && -d ${stages[0]} ]]
    owner=${stages[0]}
    list="$PWD/$(basename "$owner").evidence"
    (cd "$owner";grep -qx 0 exit_code;sha256sum --quiet -c SHA256SUMS
     sha256sum --quiet -c "$list";find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum|cmp - "$list")
    if [[ $phase = range33 ]];then
        echo '6659f3f3383e79f4f0887470737a186bc65b054f2ad8ff26bf115567e6e41c05  seed.sha256' |sha256sum --quiet -c -
        sha256sum --quiet -c seed.sha256
        sha256sum --quiet -c - <<'HASH'
585192e561c2913b44ea456b52c256f18934571ca27f823cb0fe80369c7cacad  range33.py
27e487c834838579871e333a2e66f3b68ea681fd53aa02adf594ddf0dc577f21  range33_owner.sh
98a630befde5b2a4e5090367eeb0b067d1606720eae3e4c1ae5e0937f2be3044  test_range33.py
HASH
        python3 -B range33.py "$C"|cmp - "$tag-plan.json"
        verify_range() {
            local rc=0
            python3 -B range33.py "$C" "$owner/results" --pin "$pin" || rc=$?
            [[ $rc = 0 || $rc = 2 ]] && grep -qx "$rc" "$tag-audit-exit"
        }
        verify_range |cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" "$list"
        continue
    fi
    if [[ $phase = chain32 || $phase = held33 ]];then
        echo '6659f3f3383e79f4f0887470737a186bc65b054f2ad8ff26bf115567e6e41c05  seed.sha256' |sha256sum --quiet -c -
        sha256sum --quiet -c seed.sha256
        sha256sum --quiet -c - <<'HASH'
c8ba333f12383807ed4500c1d7a700e4dbc27f40f8bab023b9b61b260926d8a2  chain32.py
57bf50a6891f3c3f5c12e839c7bb6681bb0dc55d2f9bcf1e9a58c193395a652b  test_chain32.py
228a8bd51a07472ff404644ab6471c449e83645df810acffbf86ea9733a1495d  chain32_owner.sh
HASH
        grep -qx 0 "$tag-audit-exit"
        python3 -B chain32.py "$C" --base g --layout gdqo "${screen[@]}"|cmp - "$tag-plan.json"
        python3 -B chain32.py "$C" "$owner/results" --base g --layout gdqo "${screen[@]}" --pin "$pin"|cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" "$list"
        continue
    fi
    if [[ $phase = npass ]];then
        python3 -B npass29.py --check-owner >/dev/null
        python3 -B npass29.py "$C"|cmp - "$tag-plan.json"
        python3 -B npass29.py "$C" "$owner/results" --pin "$pin"|cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" "$list"
        continue
    fi
    python3 -B "$PWD/$entry" plan "$side" --helpers "$D/pressure02" |cmp - "$tag-plan.json"
    code=$(cat "$tag-audit-exit")
    [[ $code = 0 || $code = 2 ]]
    verify() {
        local rc=0
        python3 -B "$PWD/$entry" audit "$side" --helpers "$D/pressure02" --owner "$owner" || rc=$?
        [[ $rc = "$code" ]]
    }
    verify |cmp - "$tag-audit.json"
    sha256sum "$tag-plan.json" "$tag-audit.json" "$list"
done
